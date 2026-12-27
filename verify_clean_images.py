from pathlib import Path
import csv
import shutil
import cv2

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'Clean_Reference_Candidates'
DST = ROOT / 'Verified_Clean_References'
LOG = ROOT / 'clean_reference_decisions.csv'
files = sorted(SRC.glob('*.jpg'))
if not files:
    raise SystemExit(f'No JPG images found in {SRC}')
DST.mkdir(exist_ok=True)
decisions = {}
if LOG.exists():
    with LOG.open(newline='') as f:
        decisions = {r['image_id']: r['decision'] for r in csv.DictReader(f)}

def save():
    tmp = LOG.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'decision'])
        w.writerows(sorted(decisions.items()))
    tmp.replace(LOG)

i = next((j for j,p in enumerate(files) if p.stem not in decisions or decisions[p.stem]=='skip'), len(files))
if i == len(files):
    print('All candidates reviewed. Starting at first image for optional revision.')
    i = 0
cv2.namedWindow('Clean reference review', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Clean reference review', 950, 750)
try:
    while i < len(files):
        p = files[i]
        im = cv2.imread(str(p))
        if im is None:
            print('Unreadable:', p.name); i += 1; continue
        h,w = im.shape[:2]
        scale = min(900/w, 590/h)
        im = cv2.resize(im, (max(1,int(w*scale)),max(1,int(h*scale))))
        canvas = cv2.copyMakeBorder(im, 85, 55, 0, max(0,900-im.shape[1]), cv2.BORDER_CONSTANT, value=(25,25,25))
        accepted = sum(v=='accept' for v in decisions.values())
        cv2.putText(canvas, f'{i+1}/{len(files)}  {p.stem}  Accepted: {accepted}', (10,28), cv2.FONT_HERSHEY_SIMPLEX, .65,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(canvas, 'Decision: '+decisions.get(p.stem,'unreviewed'), (10,58),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(canvas,'A Accept | R Reject | S Skip | B Back | Q Quit',(10,canvas.shape[0]-20),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
        cv2.imshow('Clean reference review',canvas)
        key = cv2.waitKey(0) & 255
        if key in (ord('q'),ord('Q'),27): break
        if key in (ord('b'),ord('B')): i=max(0,i-1); continue
        action = {ord('a'):'accept',ord('r'):'reject',ord('s'):'skip'}.get(ord(chr(key).lower())) if key < 128 else None
        if action is None: continue
        target = DST / p.name
        if action == 'accept': shutil.copy2(p,target)
        elif target.exists(): target.unlink()
        decisions[p.stem]=action
        save(); i+=1
finally:
    save(); cv2.destroyAllWindows()
    for action in ('accept','reject','skip'):
        print(action, sum(v==action for v in decisions.values()))
    print('Unreviewed:',len(files)-len(decisions))
    print('Decisions saved:',LOG)
