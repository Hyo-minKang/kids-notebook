# template.html + rec.js + weights.json -> index.html (파일 하나로 합치기)
# 사용: python3 build.py
t = open('template.html', encoding='utf-8').read()
rec = open('rec.js', encoding='utf-8').read().replace(
    "if (typeof module !== 'undefined') module.exports",
    "if (typeof module !== 'undefined' && module.exports) module.exports")
w = open('weights.json', encoding='utf-8').read()
lt = open('letters.json', encoding='utf-8').read()
import os, json
ph = json.dumps(sorted(f[:-4] for f in os.listdir('photo') if f.endswith('.jpg'))) if os.path.isdir('photo') else '[]'
open('index.html', 'w', encoding='utf-8').write(t.replace('/*REC*/', rec).replace('/*WEIGHTS*/', w).replace('/*LETTERS*/', lt).replace('/*PHOTOS*/', ph))
print('index.html written')
