import json, shutil, os

with open('sft/kaggle/dataset/payload_manifest.json') as f:
    data = json.load(f)

for item in data.get('files', []):
    src = item['src']
    dst = os.path.join('sft/kaggle/dataset', item['dst'])
    
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    
    if os.path.lexists(dst):
        try: os.remove(dst)
        except: pass
        
    if os.path.isfile(src):
        shutil.copy2(src, dst)
        print(f"✓ Copied: {item['dst']}")
    else:
        print(f"❌ Missing: {src}")
