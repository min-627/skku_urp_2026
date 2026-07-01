import os
import torch
import torchaudio

from base import WatermarkBase          # 모델 초기화 및 로드 담당 베이스 클래스
from util import random_message, hamming_distance  # 유틸 함수들


class WatermarkInferencer(WatermarkBase):
    """
    학습이 끝난 모델을 사용해 실제로 워터마크를 삽입하거나 복원하는 클래스.
    WatermarkBase를 상속받아 모델 구조와 가중치 로딩 기능을 물려받음.

    두 가지 기능:
      - embed : 오디오 파일에 워터마크를 삽입하고 저장
      - decode: 오디오 파일에서 워터마크를 읽어냄
    """

    def __init__(self, cfg):
        super().__init__(cfg)       # 부모 클래스 초기화 (모델 구조 생성 등)
        self.model.eval()           # 추론 모드: 드롭아웃·배치정규화 등을 추론용으로 설정
        self.vae.eval()             # vae(코덱 인코더/디코더)도 추론 모드


    # ── @torch.no_grad() ────────────────────────────────────────
    # 추론 시엔 그래디언트를 계산할 필요가 없음.
    # 이 데코레이터를 붙이면 메모리 절약 + 속도 향상.
    # ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def embed(self, input_path: str, output_path: str, message=None):
        """
        오디오 파일에 워터마크를 삽입하여 새 파일로 저장.

        매개변수:
          input_path  : 원본 오디오 파일 경로 (.wav 등)
          output_path : 워터마킹된 오디오를 저장할 경로
          message     : 삽입할 16비트 워터마크 (None이면 랜덤 생성)

        반환값 (딕셔너리):
          watermarked_path : 저장된 파일 경로
          message          : 실제로 삽입된 비트열 (리스트)
        """

        # ── 1. 오디오 파일 불러오기 ──────────────────────────────
        waveform, sample_rate = torchaudio.load(input_path)
        # waveform 형태: (채널 수, 샘플 수)

        # 샘플링 레이트가 다르면 16kHz로 변환 (모델이 16kHz 기준으로 학습됨)
        if sample_rate != self.sample_rate:
            waveform = torchaudio.transforms.Resample(
                sample_rate, self.sample_rate
            )(waveform)

        # ── 2. 워터마크 메시지 준비 ──────────────────────────────
        if message is None:
            # 메시지 미지정 → 랜덤 16비트 생성
            message = random_message(self.cfg.nbits, batch_size=1).to(self.device)

        elif isinstance(message, str):
            # 문자열 "1111000011110000" → 텐서 [[1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0]]
            message = torch.tensor(
                [[int(bit) for bit in message]]
            ).to(self.device)

        # ── 3. 코덱 인코더로 잠재 벡터 추출 ─────────────────────
        # waveform: (채널, 샘플) → unsqueeze(1) → (배치=1, 채널=1, 샘플)
        waveform = waveform.unsqueeze(1).to(self.device)
        feat     = self.vae.encode(waveform)   # 파형 → 잠재 벡터 z

        # ── 4. 어댑터로 워터마크 주입 ────────────────────────────
        feat_wm  = self.model(feat, message)   # z → z' (워터마크 포함)

        # ── 5. 코덱 디코더로 유사음성 생성 ───────────────────────
        wav_wm   = self.vae.decode(feat_wm)    # z' → 유사음성 파형 x'

        # ── 6. 길이 맞추기 ───────────────────────────────────────
        # 코덱 인코딩/디코딩 과정에서 길이가 살짝 달라질 수 있어서
        # 두 파형 중 짧은 쪽 길이로 맞춤
        min_length = min(waveform.size(-1), wav_wm.size(-1))
        wav        = waveform[..., :min_length]
        wav_wm     = wav_wm[...,   :min_length]

        # ── 7. 스펙트로그램 융합 (인테그레이터) ──────────────────
        # 원본 wav와 유사음성 wav_wm을 α 비율로 혼합 → 최종 x̂
        wav_wm = self.fusion_model(wav, wav_wm)

        # ── 8. 결과 파일 저장 ─────────────────────────────────────
        wav_wm_to_save = wav_wm.squeeze(1).cpu()  # GPU → CPU, 배치 차원 제거
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)   # 저장 폴더 없으면 자동 생성
        torchaudio.save(output_path, wav_wm_to_save, self.sample_rate)

        return {
            "watermarked_path": output_path,
            "message": message.squeeze(0).detach().cpu().numpy().tolist(),
            # squeeze(0): 배치 차원 제거 → 1D 텐서
            # .tolist(): 파이썬 리스트로 변환 (예: [1,0,1,0,...])
        }


    @torch.no_grad()
    def decode(self, input_path: str, label=None):
        """
        오디오 파일에서 워터마크를 읽어내는 메서드.

        매개변수:
          input_path : 워터마크가 삽입된 (또는 삽입됐을 것으로 의심되는) 오디오 경로
          label      : 정답 비트열 (알고 있다면). 있으면 예측값과 해밍 거리를 계산해
                       몇 비트나 맞았는지 확인 가능

        반환값 (딕셔너리):
          predicted_message : 복원된 16비트 워터마크
          hamming_distance  : 정답과의 비트 차이 수 (label 제공 시)
          label             : 제공된 정답 비트열 (label 제공 시)
        """

        # ── 1. 오디오 불러오기 ───────────────────────────────────
        waveform, sample_rate = torchaudio.load(input_path)
        if sample_rate != self.sample_rate:
            waveform = torchaudio.transforms.Resample(
                sample_rate, self.sample_rate
            )(waveform)

        # (채널, 샘플) → (배치=1, 채널=1, 샘플)
        wav = waveform.unsqueeze(1).to(self.device)

        # ── 2. 워터마크 복원 ─────────────────────────────────────
        # 코덱 인코더 → 잠재 벡터 → 디코더(탐지기+피라미드+MLP) → 비트열
        _, _, preds = self.model.decode_watermark(wav)
        preds = preds.squeeze(1).cpu()  # (배치, 16) → (16,) → CPU

        result = {
            "predicted_message": preds.numpy().tolist(),  # 예측된 비트열 리스트
        }

        # ── 3. 정답이 있으면 해밍 거리 계산 ─────────────────────
        # 해밍 거리: 두 비트열에서 서로 다른 비트의 개수
        # 예) 예측: [1,0,1,1,...], 정답: [1,1,1,0,...] → 해밍 거리 = 2
        if label is not None:

            # label이 어떤 형태로 들어와도 텐서로 통일
            if isinstance(label, str):
                # 문자열 → 텐서
                label_tensor = torch.tensor([[int(bit) for bit in label]])

            elif isinstance(label, (list, tuple)):
                # 리스트/튜플 → 텐서
                label_tensor = torch.tensor([list(label)])

            elif isinstance(label, torch.Tensor):
                # 이미 텐서이면 배치 차원만 맞춤
                label_tensor = label.unsqueeze(0) if label.dim() == 1 else label

            else:
                label_tensor = None  # 알 수 없는 타입이면 무시

            if label_tensor is not None:
                hd = hamming_distance(preds, label_tensor)
                result["hamming_distance"] = int(hd)             # 틀린 비트 수
                result["label"]            = label_tensor.numpy().tolist()

        return result