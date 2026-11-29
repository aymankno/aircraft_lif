### Ayman Aghel 11/29/2026
# tests for aircraft classification input layers, does NOT touch the SNN
# uses the same MOG2, seed boxes and area limits as ac_superneuromat.py so the blobs match what the model sees
import cv2
import numpy as np
import csv
import os
import subprocess
import time

video = "/Users/aymanaghel/Desktop/LIF/DKX videos/2026_10_08/BM2A1414.MP4"   # needs audio for the audio test (not the muted)
out_folder = "class_tests_out"                                               # csv + png outputs go here

run_video_test = True
run_audio_test = True

mask_frames = [420, 500, 580, 615]     # frames to save mask crops of (masks.png), near zone only
marks = [13.0, 21.1]                   # seconds to draw a line at on the spectrogram (plane enters / vanishes)

NEAR_BOX = (468, 1, 967, 747)          # same as SEED_NEAR_BOX
FAR_BOX = (974, 604, 265, 151)         # same as SEED_FAR_BOX
min_far_area = 10
max_far_area = 100
min_near_area = 100
max_near_area = 10000

FPS = 30000 / 1001                     # footage is 29.97 fps
event_gap = 15                         # frames w/o a blob that split two events
event_min = 30                         # frames an event needs to count as one
max_width_noise = 20                   # % rms; more than this = MOG2 noise, not one plane
min_move = 30                          # px; a "plane" that moves less than this is noise

start_time = time.time()
def get_time():
    secs = time.time() - start_time
    if secs < 60:
        elapsed_time = f"{secs:.3f}secs"
    else:
        time_mins = int(secs // 60)
        time_secs = int(secs % 60)
        if time_secs < 10:
            time_secs = f"0{time_secs}"
        elapsed_time = f"{time_mins}:{time_secs}"
    return elapsed_time

# BLOBS + SILHOUETTE:
def track(mask, box, min_area, max_area):     # biggest blob in the box, like track() in ac_superneuromat (shadows count too)
    x, y, w, h = box
    crop = (mask[y:y+h, x:x+w] > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(crop)
    if num_labels <= 1:
        return None
    best_i = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    area = stats[best_i, cv2.CC_STAT_AREA]
    if not (min_area <= area <= max_area):
        return None
    width = int(stats[best_i, cv2.CC_STAT_WIDTH])
    height = int(stats[best_i, cv2.CC_STAT_HEIGHT])
    left = stats[best_i, cv2.CC_STAT_LEFT]
    top = stats[best_i, cv2.CC_STAT_TOP]
    return {"area": int(area), "w": width, "h": height, "cx": x + left + width / 2, "cy": y + top + height / 2}

def silhouette(mask, blob):                   # rear view shape of the plane from its MOG2 mask
    x0 = int(round(blob["cx"] - blob["w"] / 2))
    y0 = int(round(blob["cy"] - blob["h"] / 2))
    fg = mask[y0:y0+blob["h"], x0:x0+blob["w"]] > 0
    if fg.size == 0 or not fg.any():
        return None
    col = fg.sum(0).astype(float)              # how thick the plane is at each x
    row = fg.sum(1).astype(float)              # how wide the plane is at each y
    xs = (np.arange(fg.shape[1]) - fg.shape[1] / 2) / fg.shape[1]   # -0.5 to 0.5 across the span

    def thickness(lo, hi):                     # avg thickness between lo and hi of the span, both wings
        part = (abs(xs) >= lo) & (abs(xs) < hi)
        if not part.any():
            return np.nan
        return col[part].mean()

    middle = abs(xs) < 0.08                    # fuselage
    body_ys = np.nonzero(fg[:, middle])[0]
    body_y = body_ys.mean() if body_ys.size else np.nan
    wing_y = np.argmax(row)                    # widest row = the wing

    wing_offset = (wing_y - body_y) / max(blob["h"], 1)                       # < 0 = wing above body = high wing
    nacelle = thickness(0.25, 0.40) / max(thickness(0.42, 0.48), 0.5)         # ~1 = flat wing, >> 1 = engines on the wing
    body_frac = col[middle].sum() / max(col.sum(), 1)                        # share of the plane in the middle 16%
    return {"wing_offset": round(wing_offset, 3), "nacelle": round(nacelle, 3), "body_frac": round(body_frac, 3)}

def is_clipped(blob, box):                    # touching top/left/right of the box = only part of the plane is in view
    x, y, w, h = box
    top = blob["cy"] - blob["h"] / 2
    left = blob["cx"] - blob["w"] / 2
    right = blob["cx"] + blob["w"] / 2
    return top <= y + 2 or left <= x + 2 or right >= x + w - 2               # bottom is the ground line, so it stays

def split_events(frames):                     # frames with a blob -> (start, end) of each event
    events = []
    if not frames:
        return events
    start = frames[0]
    prev = frames[0]
    for f in frames[1:]:
        if f - prev > event_gap:
            events.append((start, prev))
            start = f
        prev = f
    events.append((start, prev))
    return [e for e in events if e[1] - e[0] >= event_min]

def save_csv(name, rows):
    if not rows:
        return
    with open(os.path.join(out_folder, name), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def print_events(blob_rows, sil_rows):
    for zone, box in (("near", NEAR_BOX), ("far", FAR_BOX)):
        zone_rows = [r for r in blob_rows if r["zone"] == zone]
        for start, end in split_events([r["frame"] for r in zone_rows]):
            event = [r for r in zone_rows if start <= r["frame"] <= end]
            moved = np.ptp([r["cy"] for r in event]) + np.ptp([r["cx"] for r in event])
            event = [r for r in event if not is_clipped(r, box)]
            if len(event) < 5:
                continue
            widths = np.array([r["w"] for r in event], float)
            areas = [r["area"] for r in event]
            print()
            print(f"{zone.upper()} event frames {start}-{end} ({(end - start) / FPS:.1f} s): width {widths.max():.0f} -> {widths.min():.0f} px,"
                  f" area {max(areas)} -> {min(areas)} px")
            if moved < min_move:
                print("  barely moves, likely MOG2 noise, not a plane")
                continue
            if zone == "far" or len(event) < 20:          # far blobs are too small for the rest
                continue

            # width noise: how much width jumps around its smooth trend frame to frame
            frames = np.array([r["frame"] for r in event], float)
            trend = np.exp(np.polyval(np.polyfit(frames, np.log(widths), 2), frames))
            noise = 100 * np.std((widths - trend) / trend)
            if noise > max_width_noise:
                print(f"  width noise: {noise:.1f}% rms, erratic: likely MOG2 noise / not one plane, skipped")
                continue
            print(f"  width noise: {noise:.1f}% rms")

            # shrink tau = width / how fast it shrinks (= distance / speed for planes flying away)
            shrink = np.polyder(np.poly1d(np.polyfit(frames, widths, 3)))
            ys = np.array([r["cy"] for r in event])
            for y in (200, 400, 600):
                if ys.min() <= y <= ys.max():
                    i = np.argmin(abs(ys - y))
                    if shrink(frames[i]) < 0:
                        tau = widths[i] / -shrink(frames[i]) / FPS
                        print(f"  at y~{y}: width {widths[i]:.0f} px, shrink tau {tau:.1f} s")

            # wing_offset + nacelle by size, so you can see where they stop being reliable
            event_sil = [r for r in sil_rows if start <= r["frame"] <= end]
            for lo, hi in ((150, 100000), (100, 150), (60, 100), (20, 60)):
                group = [r for r in event_sil if lo <= r["w"] < hi]
                if len(group) < 5:
                    continue
                wo = np.array([r["wing_offset"] for r in group])
                na = np.array([r["nacelle"] for r in group])
                size = f"{lo}+" if hi == 100000 else f"{lo}-{hi}"
                print(f"  width {size} px (n={len(group)}): wing_offset {np.median(wo):+.2f} (IQR {np.percentile(wo, 25):+.2f}..{np.percentile(wo, 75):+.2f}),"
                      f" nacelle {np.median(na):.2f} (IQR {np.percentile(na, 25):.2f}..{np.percentile(na, 75):.2f})")

# VIDEO TEST:
def video_test(video):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("can't open", video)
        return
    backSub = cv2.createBackgroundSubtractorMOG2()          # same defaults as ac_superneuromat
    blob_rows = []                                          # -> blobs.csv
    sil_rows = []                                           # -> silhouette.csv
    mask_crops = []                                         # -> masks.png
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = backSub.apply(gray)

        for zone, box, min_area, max_area in (("near", NEAR_BOX, min_near_area, max_near_area),
                                              ("far", FAR_BOX, min_far_area, max_far_area)):
            blob = track(mask, box, min_area, max_area)
            if blob is None:
                continue
            t_ms = round(cap.get(cv2.CAP_PROP_POS_MSEC), 1)
            blob_rows.append({"frame": frame_idx, "t_ms": t_ms, "zone": zone, **blob})

            if zone == "near" and blob["w"] >= 20:          # silhouette needs some pixels to work with
                sil = silhouette(mask, blob)
                if sil is not None:
                    sil_rows.append({"frame": frame_idx, "w": blob["w"], "h": blob["h"], "cy": blob["cy"], **sil})

            if zone == "near" and frame_idx in mask_frames:  # grayscale | mask side by side, 2x
                x0 = max(int(blob["cx"] - blob["w"] / 2) - 10, 0)
                y0 = max(int(blob["cy"] - blob["h"] / 2) - 10, 0)
                x1 = x0 + blob["w"] + 20
                y1 = y0 + blob["h"] + 20
                pair = np.hstack([gray[y0:y1, x0:x1], mask[y0:y1, x0:x1]])
                mask_crops.append(cv2.resize(pair, (pair.shape[1] * 2, pair.shape[0] * 2), interpolation=cv2.INTER_NEAREST))

        frame_idx += 1
        if frame_idx % 3000 == 0:
            print(f"  {frame_idx} frames . . . {get_time()}")

    save_csv("blobs.csv", blob_rows)
    save_csv("silhouette.csv", sil_rows)
    if mask_crops:
        widest = max(c.shape[1] for c in mask_crops)
        stacked = [np.pad(c, ((0, 6), (0, widest - c.shape[1]))) for c in mask_crops]
        cv2.imwrite(os.path.join(out_folder, "masks.png"), np.vstack(stacked))
    elif mask_frames:
        print("no near blob on any mask_frames frame, masks.png not saved")

    print(f"{frame_idx} frames, {len(blob_rows)} blob rows, {len(sil_rows)} silhouette rows -> {out_folder}/")
    print_events(blob_rows, sil_rows)

# AUDIO TEST:
def audio_test(video):
    import scipy.io.wavfile as wavfile
    import scipy.signal as signal
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wav = os.path.join(out_folder, "audio.wav")
    try:                                                        # mono 16 kHz is plenty (engines are under 8 kHz)
        subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", "-y", wav], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print("ffmpeg failed:", e, "(brew install ffmpeg, and check the video has audio)")
        return
    sr, audio = wavfile.read(wav)
    audio = audio.astype(float) / 32768

    # band levels every 3 s (0.5 s window, 0.1 s hop)
    f, t, S = signal.stft(audio, sr, nperseg=8000, noverlap=8000 - 1600)
    power = abs(S) ** 2
    def band_db(lo, hi):
        part = (f >= lo) & (f < hi)
        return 10 * np.log10(power[part].sum(0) + 1e-12)
    total = band_db(30, 8000)
    prop = band_db(60, 300)            # prop harmonics
    mid = band_db(300, 1000)           # normal
    high = band_db(2000, 8000)         # turbine whining
    print("  t  | total | 60-300 | 300-1k | 2-8k   (dB)")
    for sec in range(0, int(len(audio) / sr), 3):
        i = np.argmin(abs(t - sec))
        print(f"{sec:4d}s {total[i]:7.1f} {prop[i]:7.1f} {mid[i]:7.1f} {high[i]:7.1f}")

    # spectrogram (0-1200 Hz) + loudness and tonal trace under it
    f, t, S = signal.spectrogram(audio, sr, nperseg=4096, noverlap=4096 - 400)
    S_db = 10 * np.log10(S + 1e-14)
    low_f = f <= 1200
    prop_f = (f >= 60) & (f <= 300)
    tonal = 10 * np.log10(S[prop_f].max(0) / np.median(S[prop_f], 0))     # peak vs median in prop band
    loud = 10 * np.log10(S[(f >= 30) & (f <= 8000)].sum(0))

    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    ax[0].pcolormesh(t, f[low_f], S_db[low_f], shading="auto",
                     vmin=np.percentile(S_db[low_f], 30), vmax=np.percentile(S_db[low_f], 99.8))
    ax[0].set_ylabel("Hz (0-1200)")
    ax[0].set_title(os.path.basename(video))
    ax[1].plot(t, loud - np.median(loud), label="loudness vs median (dB)")
    ax[1].plot(t, tonal, label="tonal: peak/median 60-300 Hz (dB)")
    for m in marks:
        ax[0].axvline(m, color="w", ls="--", lw=0.8)
        ax[1].axvline(m, color="k", ls="--", lw=0.8)
    ax[1].legend()
    ax[1].set_xlabel("s")
    plt.tight_layout()
    plt.savefig(os.path.join(out_folder, "spectrogram.png"), dpi=90)
    loudest = np.argmax(loud)
    print(f"loudest at {t[loudest]:.1f} s ({loud[loudest] - np.median(loud):.0f} dB above median)")

    # doppler: harmonic before vs after the loudest moment (NOT reliable yet, RPM changes on final)
    f, t, S = signal.spectrogram(audio, sr, nperseg=16000, noverlap=16000 - 1600)     # 1 Hz bins
    t_pass = t[np.argmax(S[(f >= 30) & (f <= 8000)].sum(0))]
    for lo, hi in ((95, 125), (145, 175), (295, 335)):
        part = (f >= lo) & (f <= hi)
        peak = f[part][S[part].argmax(0)]
        before = np.median(peak[(t > t_pass - 7) & (t < t_pass - 2)])
        after = np.median(peak[(t > t_pass + 4) & (t < t_pass + 9)])
        if np.isfinite(before) and np.isfinite(after):
            speed = 343 * (before - after) / (before + after)
            print(f"Doppler {lo}-{hi} Hz: {before:.1f} -> {after:.1f} Hz = {speed / 0.5144:.0f} kt (check against ADS-B)")
    print(f"-> {out_folder}/audio.wav, spectrogram.png")


os.makedirs(out_folder, exist_ok=True)
if run_video_test == True:
    print(f"Video test starting . . . {get_time()}")
    video_test(video)
if run_audio_test == True:
    print()
    print(f"Audio test starting . . . {get_time()}")
    audio_test(video)
print(f"FULL RUN COMPLETE . . . {get_time()}")
