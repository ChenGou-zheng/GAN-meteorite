import os
from PIL import Image
from collections import Counter

sizes = []
for file in os.listdir('meteorite'):
    if file.endswith(('.jpg','.png','.jpeg')):
        img = Image.open(os.path.join('meteorite', file))
        sizes.append(img.size)  # (width, height)

# 统计
counter = Counter(sizes)
print(f"总图片数: {len(sizes)}")
print(f"唯一尺寸数: {len(counter)}")
print("\n尺寸分布:")
for size, count in counter.most_common(20):
    print(f"  {size}: {count} 张 ({count/len(sizes)*100:.1f}%)")

# 宽高比分析
ratios = [w/h for w,h in sizes]
print(f"\n宽高比范围: {min(ratios):.2f} ~ {max(ratios):.2f}")