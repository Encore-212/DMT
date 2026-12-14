"""Extract frozen XLS-R 300M features for one PartialSpoof split."""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from common import ASVspoof2019PS, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio-dir', type=Path, required=True, help='Directory of WAV files for one split')
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--part', choices=('train', 'dev', 'eval'), required=True)
    parser.add_argument('-o', '--output-root', type=Path, required=True)
    parser.add_argument('--xlsr-model', default='facebook/wav2vec2-xls-r-300m')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--device', default='auto', help='auto, cpu, or cuda:N')
    args = parser.parse_args()

    import soundfile as sf
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    source = ASVspoof2019PS(args.output_root, args.protocol, args.part)
    output_dir = Path(source.path)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        args.xlsr_model, local_files_only=args.local_files_only)
    model = Wav2Vec2Model.from_pretrained(
        args.xlsr_model, local_files_only=args.local_files_only).to(device).eval()

    with torch.inference_mode():
        for utterance, _, _ in tqdm(source.all_info, desc=args.part):
            wav_path = args.audio_dir / f'{utterance}.wav'
            audio, sample_rate = sf.read(wav_path, dtype='float32')
            if sample_rate != 16000 or audio.ndim != 1 or len(audio) == 0:
                raise ValueError(f'Expected nonempty 16 kHz mono audio: {wav_path}')
            inputs = processor(audio, sampling_rate=sample_rate, return_tensors='pt')
            hidden = model(**inputs.to(device)).last_hidden_state.cpu()
            if hidden.shape[1] > 1050 or hidden.shape[2] != 1024:
                raise ValueError(f'Expected up to 1050 frames with 1024 channels: {wav_path}')
            output = output_dir / f'{utterance}.pt'
            temporary = output.with_suffix('.pt.tmp')
            torch.save(hidden, temporary)
            temporary.replace(output)


if __name__ == '__main__':
    main()
