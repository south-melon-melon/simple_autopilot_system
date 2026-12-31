# -*- coding: utf-8 -*-
"""把面板节点保存的 panel_NNNN.jpg 按序号合成为 panel.mp4。

用法：
    python tools/make_video.py <面板目录> [--fps auto]
--fps auto（缺省）按面板文件的保存时刻取中位间隔，视频帧率等于面板的实际输出频率。
输出：<面板目录>/panel.mp4
"""
import argparse
import glob
import os
import re
import statistics

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--fps', default='auto')
    args = ap.parse_args()
    files = glob.glob(os.path.join(args.dir, 'panel_*.jpg'))
    files.sort(key=lambda p: int(re.search(r'panel_(\d+)\.jpg$', p).group(1)))
    if not files:
        print('no panel_*.jpg in', args.dir)
        return 1
    if str(args.fps).lower() == 'auto':
        mts = sorted(os.path.getmtime(f) for f in files)
        dts = [b - a for a, b in zip(mts, mts[1:]) if b > a]
        med = statistics.median(dts) if dts else 0.0
        fps = round(1.0 / med, 2) if med > 0 else 4.0
    else:
        fps = float(args.fps)
    first = cv2.imread(files[0])
    h, w = first.shape[:2]
    out = os.path.join(args.dir, 'panel.mp4')
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for i, f in enumerate(files):
        img = first if i == 0 else cv2.imread(f)
        if img is None or img.shape[:2] != (h, w):
            continue
        vw.write(img)
    vw.release()
    print('wrote %s (%d frames, %.2f fps, %d bytes)' % (out, len(files), fps, os.path.getsize(out)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
