"""영어 단어 사진 만들기: python3 gen_photo.py <단어> ["프롬프트"]
결과는 photo/<단어>.jpg (640x640). api_key 파일의 키를 쓴다.
"""
import os
import subprocess
import sys

from google import genai

word = sys.argv[1]
prompt = sys.argv[2] if len(sys.argv) > 2 else \
    f'A single {word}, realistic photo, plain bright background, centered, square 1:1'

# 클라이언트 초기화 (api_key 파일에서 읽음)
client = genai.Client(api_key=open('api_key').read().strip())

# 나노바나나(gemini-2.5-flash-image) 모델을 호출하여 이미지 생성
# (Imagen의 generate_images 는 Gemini Developer API 키로는 거부됨)
result = client.models.generate_content(
    model='gemini-2.5-flash-image',
    contents=prompt,
    config=dict(
        response_modalities=['IMAGE'],
        image_config=dict(aspect_ratio='1:1')
    )
)

# 생성된 이미지 저장 (jpg로 바꾸고 기존 사진과 같은 640x640으로 줄임)
os.makedirs('photo', exist_ok=True)
path = f'photo/{word}.jpg'
image = next(p.inline_data for p in result.candidates[0].content.parts if p.inline_data)
with open(path, 'wb') as f:
    f.write(image.data)
subprocess.run(['sips', '-s', 'format', 'jpeg', '-z', '640', '640', path, '--out', path],
               check=True, capture_output=True)
print(f'이미지가 {path}로 저장되었습니다.')
