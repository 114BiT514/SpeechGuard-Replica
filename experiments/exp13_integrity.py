"""[M7 加分项·审计补强] 把 F7 摆正为"静默完整性失效"的决定性证据。

审计发现：原 F7 把"持密钥管理员解密后 ASR 仍认出部分敏感词"误标为"隐私渗漏"。
本实验用项目自己的口径给出三个铁证，支撑诚实重述：

  A 保密性全信道成立：攻击者视角（密文不解密）FNR 随 SNR {0,10,20}dB 扫描。
    预期 ≈100%——无密钥者无论信道如何都读不出敏感词。保密从未失效。
  B "幸存词"来源定位：20dB 管理员 naive 解密后，用 CTC 词时间戳判断每个
    被 ASR 认出的敏感词落在加密窗内还是窗外。预期绝大多数在窗外（上下文脑补/
    高频词重复），证明"渗漏"不是窗内明文还原。
  C 静默劣化定量：naive 解密窗与原始明文窗的谱相关 + 字节改动率 + 整句 WER。
    说明高 SNR 下解密输出"以假乱真"（整句 WER 低、片段可被接受）但字节已错——
    这正是 MAC 要解决的完整性问题（而非保密问题）。

运行（GPU ~10-15 分钟，ASR 走 exp8 共享缓存）：
  E:/Miniconda/envs/speechguard/python.exe experiments/exp13_integrity.py
输出：experiments/results/exp13_integrity.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

from experiments.eval_asr import librispeech_ref, normalize  # noqa: E402
from experiments.exp8_channel_cases import (  # noqa: E402
    HYP_CACHE, SEED, SR, _add_noise, pick_a2_files, transcribe_cached)

RES = os.path.join(PROJ, "experiments", "results")
SNRS = [0, 10, 20]


def _noise(wav, snr):
    return _add_noise(wav, snr, np.random.default_rng(SEED))


def _quant(x):
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def main():
    import jiwer
    from src.content.annotation import Annotation
    from src.content.encrypt import decrypt_spans, encrypt_spans, gen_key
    from src.content.sensitive_lists import SensitiveLists
    from src.content.transcribe import transcribe_with_times
    from experiments.eval_asr import load_asr

    print("== A2 采样（确定性重放，同 exp8/11）==", flush=True)
    sl = SensitiveLists.build()
    a2 = pick_a2_files(sl)
    items = []
    for f, wav, ctc, hits in a2:
        ann = Annotation.from_ctc(f, ctc)
        by_idx = {h.idx: h for h in hits}
        idxs = sorted(h.idx for h in hits)
        groups, cur = [], [idxs[0]]
        for j in idxs[1:]:
            if j == cur[-1] + 1:
                cur.append(j)
            else:
                groups.append(cur)
                cur = [j]
        groups.append(cur)
        for g in groups:
            ann.mark_words(g, by_idx[g[0]].sources[0])
        spans = ann.merge_spans(margin_frames=8)
        keys = [gen_key() for _ in spans]
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        enc = encrypt_spans(pcm, spans, keys)
        words = {h.word.upper().strip(".,!?;:") for h in hits}
        items.append({"file": f, "ref": librispeech_ref(f), "pcm": pcm,
                      "spans": spans, "keys": keys, "enc": enc, "words": words})
    print(f"{len(items)} 句 / {sum(len(it['words']) for it in items)} 敏感词", flush=True)

    model = load_asr(device="cuda:0", overrides="test_beam_size: 4")
    cache = json.load(open(HYP_CACHE, encoding="utf-8")) if os.path.exists(HYP_CACHE) else {}

    # ── A：攻击者视角（不解密）FNR 随 SNR ──
    print("== A 攻击者视角（密文不解密）==", flush=True)
    jobs = []
    for snr in SNRS:
        for i, it in enumerate(items):
            chan = _noise(it["enc"].astype(np.float32) / 32768.0, snr)
            jobs.append((f"X13|nodec|{snr}|{i}", chan.astype(np.float32)))
    transcribe_cached(model, jobs, cache)
    fnr_nodec = {}
    for snr in SNRS:
        tot = rec = 0
        for i, it in enumerate(items):
            hyp = set(normalize(cache[f"X13|nodec|{snr}|{i}"]).split())
            for w in it["words"]:
                tot += 1
                rec += (w in hyp)
        fnr_nodec[snr] = {"total": tot, "survived": rec,
                          "fnr": round(1 - rec / tot, 4)}
        print(f"  SNR={snr}dB 攻击者 FNR={fnr_nodec[snr]['fnr']:.4f} "
              f"({rec}/{tot} 认出)", flush=True)

    # ── B：20dB 管理员 naive 解密幸存词定位（窗内 vs 窗外）──
    print("== B 幸存词来源定位（20dB naive）==", flush=True)
    jobs = []
    dec20 = []
    for i, it in enumerate(items):
        chan = _noise(it["enc"].astype(np.float32) / 32768.0, 20)
        dec = decrypt_spans(_quant(chan), it["spans"], it["keys"])
        dec20.append(dec)
        jobs.append((f"X13|dec20|{i}", dec.astype(np.float32) / 32768.0))
    transcribe_cached(model, jobs, cache)

    loc = {"in_span": 0, "out_span": 0, "both": 0, "details": []}
    for i, it in enumerate(items):
        hyp = set(normalize(cache[f"X13|dec20|{i}"]).split())
        survivors = [w for w in it["words"] if w in hyp]
        if not survivors:
            continue
        # CTC 词时间戳定位每个幸存词的出现位置
        ctc_dec = transcribe_with_times(dec20[i].astype(np.float32) / 32768.0,
                                        device="cuda:0")
        span_sec = [(fs * 576 / SR, (fe + 1) * 576 / SR) for fs, fe in it["spans"]]
        for w in survivors:
            occ = [(t0, t1) for ww, t0, t1 in ctc_dec
                   if ww.upper().strip(".,!?;:") == w]
            inside = any(any(t0 < b and t1 > a for a, b in span_sec)
                         for t0, t1 in occ)
            outside = any(not any(t0 < b and t1 > a for a, b in span_sec)
                          for t0, t1 in occ)
            if inside and outside:
                loc["both"] += 1
                tag = "both"
            elif inside:
                loc["in_span"] += 1
                tag = "in_span"
            else:
                loc["out_span"] += 1
                tag = "out_span"
            loc["details"].append({"utt": os.path.basename(it["file"]),
                                   "word": w, "where": tag,
                                   "occ": [(round(a, 2), round(b, 2)) for a, b in occ]})
    print(f"  幸存词定位：窗内 {loc['in_span']} / 窗外 {loc['out_span']} / "
          f"两者 {loc['both']}", flush=True)

    # ── C：静默劣化定量（naive 解密窗保真 + 整句 WER）──
    print("== C 静默劣化定量 ==", flush=True)
    fidelity = {}
    for snr in SNRS:
        corrs, byte_chg, errs, tot = [], [], 0, 0
        for i, it in enumerate(items):
            chan = _noise(it["enc"].astype(np.float32) / 32768.0, snr)
            pcm_ch = _quant(chan)
            dec = decrypt_spans(pcm_ch, it["spans"], it["keys"])
            for fs, fe in it["spans"]:
                sl = slice(fs * 576, (fe + 1) * 576)
                p = it["pcm"][sl].astype(np.float64)
                d = dec[sl].astype(np.float64)
                if p.std() > 1e-6 and d.std() > 1e-6:
                    corrs.append(float(np.corrcoef(p, d)[0, 1]))
                byte_chg.append(float(np.mean(
                    it["enc"][sl].view(np.uint8) != pcm_ch[sl].view(np.uint8))))
            h = normalize(cache.get(f"X13|dec{snr}|{i}", "") if snr == 20 else "")
            if snr == 20:
                r = normalize(it["ref"])
                errs += round(jiwer.wer(r, h) * len(r.split()))
                tot += len(r.split())
        fidelity[snr] = {
            "mean_span_corr": round(float(np.mean(corrs)), 3),
            "mean_byte_change": round(float(np.mean(byte_chg)), 3),
            "naive_dec_utt_wer": round(100 * errs / tot, 2) if tot and snr == 20 else None}
        print(f"  SNR={snr}dB 窗相关={fidelity[snr]['mean_span_corr']} "
              f"字节改动={fidelity[snr]['mean_byte_change']}", flush=True)

    out = {"protocol": {"snrs_db": SNRS, "margin_frames": 8,
                        "asr": "Conformer beam=4",
                        "purpose": "审计补强：保密性全信道成立 + F7 摆正为静默完整性失效"},
           "A_attacker_no_decrypt_fnr": fnr_nodec,
           "B_survivor_localization_20db": loc,
           "C_naive_decrypt_fidelity": fidelity}
    json.dump(out, open(os.path.join(RES, "exp13_integrity.json"), "w",
                        encoding="utf-8"), indent=1, ensure_ascii=False)
    print("-> experiments/results/exp13_integrity.json", flush=True)


if __name__ == "__main__":
    main()