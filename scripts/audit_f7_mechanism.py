"""审计探针：验证加分项 F7"轻微噪声→部分明文渗漏"的真实机理。

不依赖 ASR/GPU，纯信号层定量回答三个问题：
  Q1 高 SNR(20dB) 噪声到底改变了加密窗内多少字节？（文档称"只改变少量字节"）
  Q2 解密后的敏感窗与原始明文窗的相关性/能量？（文档称"大部分明文原样还原"）
  Q3 密文窗（攻击者不解密视角）与明文的相关性？（隐私面是否真的被打破）

结论判据：
  若 Q1≈100% 字节被改 且 Q2 相关≈0、窗内为响亮噪声 → "部分明文还原"被证伪，
  F7 的"渗漏"另有来源（ASR 上下文/高频词重复），需进一步用 ASR 定位。

运行：E:/Miniconda/envs/speechguard/python.exe scripts/audit_f7_mechanism.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import soundfile as sf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

from src.content.encrypt import decrypt_spans, encrypt_spans, gen_key  # noqa: E402

SR = 16000
SEED = 808


def add_noise(wav, snr_db, rng):
    rms = np.sqrt(np.mean(wav ** 2)) + 1e-12
    sigma = rms / (10 ** (snr_db / 20))
    return wav + rng.normal(0.0, sigma, len(wav))


def main():
    files = sorted(glob.glob(os.path.join(
        PROJ, "data", "librispeech", "LibriSpeech", "test-clean", "*", "*", "*.flac")))[:12]

    print(f"{'utt':>22} {'SNR':>4} {'字节改动%':>9} {'δRMS(LSB)':>10} "
          f"{'解密窗corr':>10} {'解密窗RMS':>10} {'明文窗RMS':>10} {'密文窗corr':>10}")
    for f in files:
        wav, _ = sf.read(f)
        wav = np.asarray(wav, np.float64)
        n = len(wav)
        # 取中段一个 ~0.5s 的窗作为"敏感窗"（机理与具体词无关）
        fs = (n // 576) // 3
        fe = fs + 14
        spans = [(fs, fe)]
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        keys = [gen_key()]
        enc = encrypt_spans(pcm, spans, keys)
        sl = slice(fs * 576, (fe + 1) * 576)
        plain_win = pcm[sl].astype(np.float64) / 32768.0

        for snr in (20, 10, 0):
            rng = np.random.default_rng(SEED)
            chan = add_noise(enc.astype(np.float32) / 32768.0, snr, rng)
            # 与 exp9 完全一致的重量化（*32767 截断）
            pcm_ch = (np.clip(chan, -1, 1) * 32767).astype(np.int16)
            dec = decrypt_spans(pcm_ch, spans, keys)
            dec_win = dec[sl].astype(np.float64) / 32768.0
            enc_win_before = enc[sl]
            enc_win_after = pcm_ch[sl]
            byte_changed = np.mean(enc_win_before.view(np.uint8)
                                   != enc_win_after.view(np.uint8)) * 100
            delta_rms = np.sqrt(np.mean(
                (enc_win_after.astype(np.float64) - enc_win_before.astype(np.float64)) ** 2))
            cc_dec = np.corrcoef(dec_win, plain_win)[0, 1]
            # 攻击者视角：不解密，直接拿信道后的密文窗
            cc_enc = np.corrcoef(enc_win_after.astype(np.float64) / 32768.0, plain_win)[0, 1]
            print(f"{os.path.basename(f):>22} {snr:>4} {byte_changed:>9.2f} "
                  f"{delta_rms:>10.1f} {cc_dec:>10.3f} "
                  f"{np.sqrt(np.mean(dec_win**2)):>10.4f} "
                  f"{np.sqrt(np.mean(plain_win**2)):>10.4f} {cc_enc:>10.3f}")

    # 对照：clean（无噪声）往返，确认基线相关=1
    print("\n[clean 对照] 解密窗与明文窗相关应≈1.0：")
    for f in files[:3]:
        wav, _ = sf.read(f)
        wav = np.asarray(wav, np.float64)
        n = len(wav)
        fs = (n // 576) // 3
        spans = [(fs, fs + 14)]
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        keys = [gen_key()]
        enc = encrypt_spans(pcm, spans, keys)
        dec = decrypt_spans(enc, spans, keys)
        sl = slice(fs * 576, (fs + 15) * 576)
        cc = np.corrcoef(dec[sl].astype(np.float64), pcm[sl].astype(np.float64))[0, 1]
        print(f"  {os.path.basename(f)}: corr={cc:.4f}")


if __name__ == "__main__":
    main()