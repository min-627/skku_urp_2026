from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from speechtokenizer.modules.seanet import SEANetEncoder  # 사전학습된 코덱 인코더
from util import chunks_to_bits  # 16진수 청크 → 이진 비트 변환 유틸


# ══════════════════════════════════════════════════════════════════
# SkipGatedBlock — 어댑터 A의 기본 빌딩 블록
# ══════════════════════════════════════════════════════════════════
class SkipGatedBlock(nn.Module):
    """
    논문의 어댑터 A를 구성하는 skip-gated 합성곱 블록.

    핵심 아이디어:
      - conv  : 일반 합성곱 → 워터마크 정보를 담은 변환값 계산
      - gate  : 또 다른 합성곱 → 0~1 사이 게이트 값 계산 (얼마나 통과시킬지)
      - output = conv_output × gate  (게이팅: 필요한 정보만 선택적으로 통과)
      - skip  : 입력을 그대로 더해줌 → 원본 음성 특성(z)이 크게 무너지지 않도록 보호

    비유: 물을 틀어도 밸브(gate)가 조절해서 적당량만 통과시키고,
          원래 파이프(skip)도 살아있어서 원본 정보가 유지됨.
    """
    def __init__(self, c_in, c_out, kernel_size, stride, padding):
        super().__init__()
        # 실제 변환을 담당하는 합성곱
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size,
                              stride=stride, padding=padding, bias=True)
        # 게이트 역할: 각 위치에서 얼마나 통과시킬지 0~1로 결정
        self.gate = nn.Conv2d(c_in, c_out, kernel_size=kernel_size,
                              stride=stride, padding=padding, bias=True)

        # skip connection 가능 여부: 입출력 채널이 같고 stride=1일 때만 가능
        self.skip_connection = (
            c_in == c_out and
            (stride == 1 if isinstance(stride, int) else all(s == 1 for s in stride))
        )
        # 채널은 같지만 stride≠1인 경우: 크기를 맞춰주는 프로젝션 필요
        self.has_skip_proj = (c_in == c_out) and not self.skip_connection

    def forward(self, x):
        conv_output = self.conv(x)                      # 변환값
        gated_output = torch.sigmoid(self.gate(x))      # 게이트 값 (0~1)
        output = conv_output * gated_output             # 게이팅 적용

        if self.skip_connection:
            output.add_(x)                              # 입력을 그대로 더함 (잔차 연결)
        elif self.has_skip_proj:
            # 크기가 달라서 그대로 더할 수 없을 때: 크기를 output에 맞게 조정 후 더함
            skip_output = F.adaptive_avg_pool2d(x, output.shape[2:])
            output.add_(skip_output)
        return output


# ══════════════════════════════════════════════════════════════════
# WatermarkDecoder — 워터마크 디코더
# ══════════════════════════════════════════════════════════════════
class WatermarkDecoder(nn.Module):
    """
    워터마킹된 오디오에서 숨겨진 워터마크 비트를 복원하는 모듈.

    구성:
      1. proj            : 잠재 벡터 차원 변환 (d_model로 맞춤)
      2. detect_encoder  : 시간 탐지기 — 각 프레임이 유성음일 확률 p 예측 (1D Conv)
      3. message_encoder : 특성 피라미드 추출기 — 6층 2D CNN으로 다중 스케일 특성 추출
      4. d_proj_*        : 각 스케일의 잠재 차원을 1로 투영 (시간 축 정렬)
      5. message_head    : 최종 MLP — 통합 특성 → 워터마크 로짓
    """
    def __init__(self, input_channels, nbits, nchunk_size, hidden_dim, d_model):
        super().__init__()
        self.nchunk_size = nchunk_size  # 한 번에 처리할 비트 수 (=4)
        assert nbits % nchunk_size == 0
        self.nbits = nbits              # 전체 비트 수 (=16)
        self.d_model = d_model          # 내부 특성 차원 (=256)
        self.nchunks = nbits // nchunk_size  # 청크 수 = 16/4 = 4 (16진수 자리 수)

        # 입력 잠재 벡터를 d_model 차원으로 변환
        self.proj = nn.Linear(input_channels, d_model)

        # ── 시간 탐지기: 각 프레임이 유성음인지 확률 예측 ──
        # 4층 1D Conv (논문) — 실제 구현은 5층이지만 동일한 역할
        # 출력: 프레임마다 스칼라 1개 → sigmoid로 0~1 확률로 변환
        self.detect_encoder = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(d_model, 1, kernel_size=3, padding=1),  # 최종 출력: 채널 1개
        )

        # ── 특성 피라미드: 6층 2D CNN ──
        # 각 층마다 채널 수가 두 배씩 증가 (16→32→64→128→256→512)
        # stride=(2,1): 잠재 차원(D)은 절반으로 줄고, 시간(T)은 유지
        self.message_encoder = nn.ModuleList([
            nn.Conv2d(1,   16,  kernel_size=(5, 3), stride=(2, 1), padding=(0, 1)), nn.GELU(),
            nn.Conv2d(16,  32,  kernel_size=(5, 3), stride=(2, 1), padding=(0, 1)), nn.GELU(),
            nn.Conv2d(32,  64,  kernel_size=(5, 3), stride=(2, 1), padding=(0, 1)), nn.GELU(),
            nn.Conv2d(64,  128, kernel_size=(5, 3), stride=(2, 1), padding=(0, 1)), nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=(5, 3), stride=(2, 1), padding=(0, 1)), nn.GELU(),
            nn.Conv2d(256, 512, kernel_size=(5, 3), stride=(1, 1), padding=(0, 1)),  # 마지막 층: stride=1
        ])

        # 각 스케일의 잠재 차원(D/2^i)을 1로 압축하는 FC 층
        # 숫자(126, 61, ...)는 각 층 통과 후 실제 D 차원 크기
        self.d_proj_16  = nn.Linear(126, 1)
        self.d_proj_32  = nn.Linear(61,  1)
        self.d_proj_64  = nn.Linear(29,  1)
        self.d_proj_128 = nn.Linear(13,  1)
        self.d_proj_256 = nn.Linear(5,   1)
        self.d_projs = [self.d_proj_16, self.d_proj_32,
                        self.d_proj_64, self.d_proj_128, self.d_proj_256]

        # ── MLP 디코딩 헤드 ──
        # 입력: 모든 스케일 채널 합산 (512+256+128+64+32+16 = 1008)
        # 출력: nchunks × 2^nchunk_size = 4 × 16 = 64 (각 16진수 자리의 확률)
        self.message_head = nn.Sequential(
            nn.Linear(512 + 256 + 128 + 64 + 32 + 16, 1024), nn.GELU(),
            nn.Linear(1024, 2**nchunk_size * self.nchunks),
        )

    def forward(self, x):
        """
        x: 잠재 벡터 (배치, 잠재차원, 시간)
        반환: (frame_logits, chunk_logits)
          - frame_logits : 각 프레임의 유성음 로짓 (시간 탐지기 출력, sigmoid 전)
          - chunk_logits : 4자리 × 16클래스 분류 로짓 (워터마크 복원용)
        """
        batch_size = x.shape[0]

        # 잠재 차원을 d_model로 변환 (transpose: 차원 순서 바꿔서 Linear 적용 후 복원)
        x = self.proj(x.transpose(-1, -2)).transpose(-1, -2)

        # ── 시간 탐지기 ──
        frame_logits = self.detect_encoder(x).squeeze(1)  # (배치, 시간)
        temperature = 2.0  # 소프트닝: 너무 극단적인 0/1을 완화
        # 유성음 확률로 변환, 최솟값 0.01 보장 (완전히 0이 되면 그래디언트 소실)
        frame_weights = torch.sigmoid(frame_logits / temperature).clamp(min=0.01, max=1.0)

        # ── 특성 피라미드 추출 ──
        # 2D Conv를 위해 채널 차원 추가: (배치, 1, 잠재차원, 시간)
        current_feat = x.unsqueeze(1)
        multi_scale_features = []
        d_proj_idx = 0

        for layer in self.message_encoder:
            current_feat = layer(current_feat)  # Conv2d 또는 GELU 통과

            if isinstance(layer, nn.Conv2d):
                # Conv2d 직후: 각 스케일의 특성 맵을 시간 축으로 투영
                B, C, D, T = current_feat.shape  # 배치, 채널, 잠재차원, 시간

                if D != 1:
                    # 잠재 차원(D)이 아직 남아있으면 FC로 1로 압축
                    feat_trans = current_feat.permute(0, 1, 3, 2)  # (B, C, T, D)
                    feat_flat  = feat_trans.reshape(-1, D)           # (B*C*T, D)
                    feat_proj  = self.d_projs[d_proj_idx](feat_flat) \
                                     .reshape(B, C, T, 1).squeeze(-1)  # (B, C, T)
                else:
                    # 이미 D=1이면 그냥 squeeze
                    feat_proj = current_feat.squeeze(2)  # (B, C, T)

                multi_scale_features.append(feat_proj)
                d_proj_idx += 1

        # 6개 스케일 특성을 채널 차원으로 이어 붙임: (배치, 1008, 시간)
        # permute로 (배치, 시간, 1008)로 변환해서 MLP 입력에 맞춤
        combined_features = torch.cat(multi_scale_features, dim=1).permute(0, 2, 1)

        # ── MLP 디코딩 ──
        time_logits = self.message_head(combined_features)  # (배치, 시간, 64)

        # 시간 가중 집계: 유성음 확률이 높은 프레임의 로짓을 강하게 반영
        weighted_logits = time_logits * frame_weights.unsqueeze(-1)
        weight_sum  = frame_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        avg_logits  = weighted_logits.sum(dim=1) / weight_sum  # (배치, 64)

        # (배치, 4자리, 16클래스) 형태로 재구성
        chunk_logits = avg_logits.reshape(batch_size, self.nchunks, 2 ** self.nchunk_size)
        return frame_logits, chunk_logits

    def detect_watermark(self, x):
        """
        forward 결과에서 실제 비트열을 복원하는 메서드.
        argmax → 16진수 인덱스 → 이진 비트 변환
        """
        frame_logits, chunk_logits = self.forward(x)
        chunk_probs   = F.softmax(chunk_logits, dim=-1)       # 확률로 변환
        chunk_indices = torch.argmax(chunk_probs, dim=-1)     # 각 자리에서 가장 높은 클래스 선택
        chunk_values  = [chunk_indices[:, i] for i in range(self.nchunks)]
        binary_message = chunks_to_bits(chunk_values, self.nchunk_size)  # → 16비트
        return frame_logits, chunk_logits, binary_message


# ══════════════════════════════════════════════════════════════════
# WatermarkEmbedder — 워터마크 임베더 (어댑터 A)
# ══════════════════════════════════════════════════════════════════
class WatermarkEmbedder(nn.Module):
    """
    잠재 벡터 z에 워터마크 비트 w를 주입하여 수정된 z'을 만드는 모듈.
    논문의 어댑터 A에 해당.

    처리 흐름:
      1. 비트 임베딩: 16비트 → 임베딩 벡터 we 생성
      2. z와 we를 이어 붙여 combined_input 구성
      3. 6층 SkipGatedBlock CNN으로 변환
      4. 원본 z에 변환 결과를 더함 (잔차 연결 → 음성 특성 보존)
    """
    def __init__(self, nbits, input_dim, hidden_dim, d_model):
        super().__init__()
        self.nbits      = nbits       # 워터마크 비트 수 (16)
        self.hidden_dim = hidden_dim  # CNN 내부 채널 수 (32)
        self.input_dim  = input_dim   # 잠재 벡터 차원 (1024)

        # 잠재 차원을 d_model로 축소 (Linear)
        self.proj = nn.Linear(input_dim, d_model)

        # 비트 임베딩 테이블: 비트 0과 1을 각각 다른 벡터로 표현
        # 크기: 2*nbits = 32 (각 비트 위치마다 0/1 두 가지 임베딩)
        self.msg_embedding = nn.Embedding(2 * nbits, d_model)

        # 6층 SkipGatedBlock CNN (어댑터 A 본체)
        # 입력 채널 1+1=2: z 채널 1개 + 워터마크 임베딩 채널 1개
        self.conv_layers = nn.Sequential(
            SkipGatedBlock(1 + 1,      hidden_dim, kernel_size=3, stride=1, padding=1),
            SkipGatedBlock(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            SkipGatedBlock(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            SkipGatedBlock(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            SkipGatedBlock(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            SkipGatedBlock(hidden_dim, 1,          kernel_size=3, stride=1, padding=1),
        )

        # CNN 출력을 다시 원래 잠재 차원(input_dim)으로 복원
        self.out_proj = nn.Conv1d(d_model, input_dim, kernel_size=1)

    def embed_bits(self, message):
        """
        16비트 메시지를 하나의 임베딩 벡터 we로 변환.

        각 비트 위치 i에서:
          - 비트값이 0이면 임베딩 테이블의 2i번째 행 선택
          - 비트값이 1이면 임베딩 테이블의 2i+1번째 행 선택
        16개 벡터를 모두 더해서 하나의 we를 만듦.
        """
        # message + [0,2,4,...,30]: 각 비트 위치에 맞는 임베딩 인덱스 계산
        idx = message + torch.arange(self.nbits, device=message.device) * 2
        emb = self.msg_embedding(idx)          # (배치, 16, d_model)
        return emb.sum(dim=1).unsqueeze(1)     # (배치, 1, d_model) — 16개 합산

    def forward(self, hidden, msg):
        """
        hidden: 잠재 벡터 z (배치, 잠재차원, 시간)
        msg   : 워터마크 비트열 (배치, 16)
        반환  : 수정된 잠재 벡터 z' (원본 z + 워터마크 변환값)
        """
        seq_len     = hidden.shape[-1]
        hidden_orig = hidden  # 나중에 잔차 연결에 쓸 원본 z 보존

        # 잠재 차원 축소
        hidden  = self.proj(hidden.transpose(-1, -2)).transpose(-1, -2)
        msg_emb = self.embed_bits(msg)  # (배치, 1, d_model)

        # 2D Conv 입력을 위해 채널 차원 추가: (배치, 1, d_model, 시간)
        if hidden.dim() == 3:
            hidden = hidden.unsqueeze(1)

        # z와 워터마크 임베딩을 채널 방향으로 이어 붙임
        # msg_emb를 시간 방향으로 복제(expand)해서 z와 같은 시간 길이로 만듦
        combined_input = torch.cat(
            [hidden, msg_emb.unsqueeze(-1).expand(-1, -1, -1, seq_len)], dim=1
        )  # (배치, 2, d_model, 시간)

        # 6층 SkipGatedBlock 통과 → 워터마크 변환값 계산
        x      = self.conv_layers(combined_input)
        output = x.squeeze(1)          # 채널 차원 제거
        output = self.out_proj(output) # 원래 잠재 차원으로 복원

        # 잔차 연결: 원본 z에 변환값을 더함 → z' = z + Δz
        # 이 덕분에 어댑터가 "세밀한 변형"만 추가하고 음성 특성을 크게 바꾸지 않음
        output = hidden_orig + output
        return output


# ══════════════════════════════════════════════════════════════════
# WatermarkModel — 전체 워터마크 모델 (임베더 + 디코더 통합)
# ══════════════════════════════════════════════════════════════════
class WatermarkModel(nn.Module):
    """
    코덱 인코더(encoder) + 어댑터(embedder) + 디코더(detector) 통합 모듈.

    학습된 음성 코덱 인코더를 동결하지 않고 SEANetEncoder로 새로 구성한 점이 특이.
    (실제 코드에서는 SpeechTokenizer 가중치를 로드해서 초기화할 것으로 추정)
    """
    def __init__(self, config):
        super().__init__()
        self.nbits      = config.nbits
        self.nfft       = config.wm_mb.nfft
        self.sr         = config.wm_mb.sr
        self.latent_dim = 1024  # 잠재 벡터 차원

        # 코덱 인코더 (SEANet 구조 — SpeechTokenizer와 동일한 아키텍처)
        # ratios=[8,5,4,2]: 시간 방향 다운샘플링 비율 (총 8×5×4×2=320배 압축)
        self.encoder = SEANetEncoder(
            n_filters=64,
            dimension=self.latent_dim,
            ratios=[8, 5, 4, 2],
            lstm=2,
            dilation_base=2,
            residual_kernel_size=3,
            n_residual_layers=1,
            activation="ELU",
            bidirectional=True,  # 양방향 LSTM: 앞뒤 문맥 모두 참조
        )

        # 어댑터 A: 잠재 공간에 워터마크 주입
        self.embedder = WatermarkEmbedder(
            nbits=config.nbits,
            input_dim=self.latent_dim,
            hidden_dim=32,
            d_model=256
        )

        # 디코더: 워터마크 복원
        self.detector = WatermarkDecoder(
            self.latent_dim,
            config.nbits,
            nchunk_size=config.wm_mb.nchunk_size,
            hidden_dim=32,
            d_model=256
        )

    def decode_watermark(self, x: torch.Tensor) -> Tuple[Any, ...]:
        """
        오디오 x에서 워터마크를 복원.
        x → 코덱 인코더 → 잠재 벡터 ẑ → 디코더 → 비트열 ŵ
        """
        embedding = self.encoder(x)  # 오디오를 잠재 벡터로 변환
        frame_logits, chunk_logits, binary_message = \
            self.detector.detect_watermark(embedding)
        return embedding, (frame_logits, chunk_logits), binary_message

    def forward(self, feat: torch.Tensor,
                message: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        잠재 벡터 feat에 워터마크 message를 삽입하여 수정된 잠재 벡터 반환.
        (코덱 인코더는 inferencer에서 별도로 호출하므로 여기선 feat를 바로 받음)
        """
        feat_wm = self.embedder(feat, message)
        return feat_wm


# ══════════════════════════════════════════════════════════════════
# AudioFusionModel — 인테그레이터 I (스펙트로그램 융합)
# ══════════════════════════════════════════════════════════════════
class AudioFusionModel(nn.Module):
    """
    논문의 인테그레이터 I에 해당하는 모듈.
    원본 wav_orig와 유사음성 wav_wm을 스펙트로그램 도메인에서 α 비율로 혼합.

    처리 흐름:
      1. 두 오디오를 각각 STFT → 복소 스펙트로그램 (실수부 + 허수부)
      2. 4채널 입력(실수_원본, 허수_원본, 실수_유사음성, 허수_유사음성)을
         4층 2D CNN에 통과 → 위치별 융합 가중치 α (0~1) 예측
      3. α로 가중 혼합 후 ISTFT → 최종 워터마킹 오디오

    논문 수식: sw = sx' × α + sx × (1−α)
    주의: 코드에서는 α 역할이 반전되어 있음
          real_fused = real_orig × α + real_wm × (1−α)
          즉 α가 높을수록 원본 비율이 높고, 낮을수록 유사음성 비율이 높음
    """
    def __init__(self, n_fft=256, hop_length=64, win_length=256,
                 hidden_dim=64, nbits=16):
        super().__init__()
        self.n_fft      = n_fft       # FFT 포인트 수 (주파수 해상도 결정)
        self.hop_length = hop_length  # 프레임 이동 간격 (시간 해상도 결정)
        self.win_length = win_length  # 윈도우 크기
        self.hidden_dim = hidden_dim

        # 4층 2D CNN: 스펙트로그램을 보고 위치별 융합 가중치 α 예측
        # 입력 채널 4 = 실수_원본 + 허수_원본 + 실수_유사음성 + 허수_유사음성
        # 출력 채널 2 = 실수부 α + 허수부 α (실수부와 허수부를 따로 가중치 적용)
        # Sigmoid: 출력을 반드시 0~1 사이로 압축 (혼합 비율이므로)
        self.weight_net = nn.Sequential(
            nn.Conv2d(4,          hidden_dim, kernel_size=(3, 3), padding=(1, 1)), nn.LeakyReLU(0.1),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(3, 3), padding=(1, 1)), nn.LeakyReLU(0.1),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(3, 3), padding=(1, 1)), nn.LeakyReLU(0.1),
            nn.Conv2d(hidden_dim, 2,          kernel_size=(3, 3), padding=(1, 1)), nn.Sigmoid(),
        )

    def forward(self, wav_orig, wav_wm):
        """
        wav_orig: 원본 오디오 (배치, 1, 시간)
        wav_wm  : 코덱 디코더가 생성한 유사음성 워터마크 오디오 (배치, 1, 시간)
        반환    : 융합된 최종 워터마킹 오디오 (배치, 1, 시간)
        """
        wav_orig = wav_orig.detach()  # 원본은 학습 대상이 아니므로 그래디언트 차단

        # ── 원본 오디오 STFT ──
        stft_orig = torch.stft(
            wav_orig.squeeze(1),      # (배치, 시간) 형태로 변환
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length).to(wav_orig.device),
            return_complex=True       # 복소수 형태로 반환
        )
        real_orig, imag_orig = stft_orig.real, stft_orig.imag  # 실수부, 허수부 분리

        # ── 유사음성 STFT ──
        stft_wm = torch.stft(
            wav_wm.squeeze(1),
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length).to(wav_wm.device),
            return_complex=True
        )
        real_wm, imag_wm = stft_wm.real, stft_wm.imag

        # ── 4채널 입력 구성 후 CNN으로 α 예측 ──
        complex_input = torch.stack([real_orig, imag_orig, real_wm, imag_wm], dim=1)
        alpha_weights = self.weight_net(complex_input)  # (배치, 2, 주파수, 시간)
        alpha_real = alpha_weights[:, 0, :, :]  # 실수부용 가중치
        alpha_imag = alpha_weights[:, 1, :, :]  # 허수부용 가중치

        # ── 스펙트로그램 혼합 ──
        # α가 높을수록 원본 비중이 높고, 낮을수록 유사음성(워터마크) 비중이 높음
        real_fused = real_orig * alpha_real + real_wm * (1 - alpha_real)
        imag_fused = imag_orig * alpha_imag + imag_wm * (1 - alpha_imag)

        # ── 역 STFT: 스펙트로그램 → 파형 복원 ──
        final_stft = torch.complex(real_fused, imag_fused)
        wav_fused  = torch.istft(
            final_stft.to(wav_orig.device),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length).to(wav_orig.device),
            length=wav_orig.shape[-1]  # 원본과 동일한 길이로 자름
        ).unsqueeze(1)  # (배치, 1, 시간) 형태로 채널 차원 복원

        return wav_fused