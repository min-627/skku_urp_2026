import warnings
warnings.filterwarnings("ignore")  # 경고 메시지 무시 (출력 깔끔하게)

import argparse  # 터미널에서 명령어 인자를 받기 위한 라이브러리
from types import SimpleNamespace  # 딕셔너리처럼 쓰지만 .속성 으로 접근 가능한 간단한 객체

from inferencer import WatermarkInferencer  # 워터마크 삽입/디코딩 실행 클래스


# ── 상수 정의 ──────────────────────────────────────────────
NCHUNK_SIZE = 4       # 16비트를 4비트씩 묶어서 처리 (4비트 = 16진수 1자리)
NBITS = 16            # 워터마크 비트 수 (논문에서 n=16)
SAMPLE_RATE = 16000   # 오디오 샘플링 레이트 (1초에 16000개 샘플 = 16kHz)
CHECKPOINT_PATH = "weight.pth"  # 학습된 모델 가중치 파일 경로


def build_cfg(device: str) -> SimpleNamespace:
    """
    모델 실행에 필요한 설정값들을 하나의 객체로 묶어서 반환하는 함수.
    cfg.device 처럼 점(.)으로 접근할 수 있어서 딕셔너리보다 편리함.
    """
    cfg = SimpleNamespace(
        device=device,         # 실행 장치: "cpu" 또는 "cuda" (GPU)
        local_rank=None,       # 분산 학습 시 GPU 번호 (추론 시엔 안 씀)
        sample_rate=SAMPLE_RATE,
        nbits=NBITS,
        wm_mb=SimpleNamespace(
            nfft=256,              # STFT FFT 포인트 수 (스펙트로그램 주파수 해상도)
            sr=SAMPLE_RATE,
            nchunk_size=NCHUNK_SIZE,
        ),
    )
    return cfg


def main():
    # ── 터미널 명령어 파서 설정 ──────────────────────────────
    parser = argparse.ArgumentParser(description="AlignMark")

    # 하위 명령어(subcommand) 등록: "embed" 또는 "decode" 중 하나를 선택
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # --- "embed" 명령어: 오디오에 워터마크를 삽입 ---
    p_embed = subparsers.add_parser("embed", help="Embed watermark into audio")
    p_embed.add_argument("--input",   required=True, help="워터마크를 넣을 원본 오디오 파일 경로")
    p_embed.add_argument("--output",  required=True, help="워터마크가 삽입된 결과 오디오 저장 경로")
    p_embed.add_argument("--message", default=None,  help="삽입할 워터마크 비트 문자열 (예: 1111000011110000). 없으면 랜덤 생성")
    p_embed.add_argument("--device",  default="cpu")

    # --- "decode" 명령어: 오디오에서 워터마크를 읽어냄 ---
    p_decode = subparsers.add_parser("decode", help="Decode watermark from audio")
    p_decode.add_argument("--input", required=True, help="워터마크를 읽어낼 오디오 파일 경로")
    p_decode.add_argument("--label", default=None,  help="정답 비트열 (있으면 예측값과 해밍 거리를 계산해서 정확도 확인 가능)")
    p_decode.add_argument("--device", default="cpu")

    args = parser.parse_args()  # 터미널에서 입력한 인자들을 파싱

    # ── 설정 생성 및 모델 로드 ────────────────────────────────
    cfg = build_cfg(args.device)
    inferencer = WatermarkInferencer(cfg)           # 추론 객체 생성
    inferencer.load_model(checkpoint_path=CHECKPOINT_PATH)  # 학습된 가중치 불러오기

    # ── 명령어에 따라 분기 ────────────────────────────────────
    if args.cmd == "embed":

        # ── 스테레오(2채널) 오디오를 모노(1채널)로 변환하는 전처리 ──
        # AlignMark은 모노 오디오만 처리하므로, 스테레오 파일이 들어오면
        # 첫 번째 채널(왼쪽)만 남기고 덮어쓴 뒤 진행함
        import torchaudio
        waveform, sample_rate = torchaudio.load(args.input)
        if waveform.shape[0] == 2:  # shape[0]이 채널 수 (2면 스테레오)
            torchaudio.save(args.input, waveform[0:1], sample_rate)  # 0번 채널(왼쪽)만 저장
        # ─────────────────────────────────────────────────────

        result = inferencer.embed(args.input, args.output, message=args.message)

    else:  # decode
        result = inferencer.decode(args.input, label=args.label)

    print(result)  # 결과 출력 (삽입된 비트열 또는 복원된 비트열)


if __name__ == "__main__":
    main()