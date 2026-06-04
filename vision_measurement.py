import cv2
import numpy as np
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ==================== 工具函数 ====================
def imread_chinese(path):
    """ 解决 OpenCV 不支持中文路径的问题 """
    stream = open(path, "rb").read()
    arr = np.frombuffer(stream, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def crop_with_padding(image, x, y, w, h, fill=255):
    """
    从 image 中裁剪矩形区域 (x, y, w, h)，超出边界的部分用 fill 颜色填充。
    返回大小固定为 (h, w) 的图像。
    为什么需要？ 定位角点时 ROI 可能超出产品边界，避免坐标越界。
    """
    img_h, img_w = image.shape[:2]
    # 计算有效区域
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)
    # 创建填充画布
    if len(image.shape) == 3:
        roi = np.full((h, w, 3), fill, dtype=image.dtype)
    else:
        roi = np.full((h, w), fill, dtype=image.dtype)
    # 计算粘贴位置
    px = x1 - x
    py = y1 - y
    roi[py:py+(y2-y1), px:px+(x2-x1)] = image[y1:y2, x1:x2]
    return roi

def find_edge_points(roi, direction='vertical', scan_forward=True):
    """
    在二值化后的 ROI 中找边缘点。
    direction: 'vertical' 找水平边缘（扫描每一列，从上往下或从下往上）
               'horizontal' 找竖直边缘（扫描每一行，从左往右或从右往左）
    scan_forward: True 表示从正方向扫描（从上到下/从左到右）
    return: 边缘点列表 [(x, y), ...]
    为什么这样设计？
        边缘附近可能受噪声影响，逐行/列扫描找到第一个黑色像素，
        比直接用梯度算子更稳定，适合二值图。
    """
    # 统一二值化（阈值 150）
    if len(roi.shape) == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi
    _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    h, w = binary.shape
    points = []

    if direction == 'horizontal':   # 找竖直边缘
        col_range = range(w) if scan_forward else range(w-1, -1, -1)
        for y in range(h):
            for x in col_range:
                if binary[y, x] == 0:    # 黑色为产品
                    points.append((x, y))
                    break
    else:  # vertical，找水平边缘
        row_range = range(h) if scan_forward else range(h-1, -1, -1)
        for x in range(w):
            for y in row_range:
                if binary[y, x] == 0:
                    points.append((x, y))
                    break
    return points


# ==================== 1. 读取图片 ====================
img_path = "1.bmp"
img = imread_chinese(img_path)
if img is None:
    print("图片读取失败，请检查路径")
    exit()

# ==================== 2. 二值化 + 轮廓（用于初始裁剪） ====================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
binary_inv = cv2.bitwise_not(binary)
contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if not contours:
    print("没找到轮廓")
    exit()
max_contour = max(contours, key=cv2.contourArea)

# ==================== 3. 第一次裁剪（扩展150像素，方便观察） ====================
x, y, w, h = cv2.boundingRect(max_contour)
x1 = max(0, x - 150)
y1 = max(0, y - 150)
x2 = min(img.shape[1], x + w + 150)
y2 = min(img.shape[0], y + h + 150)
cropped1 = img[y1:y2, x1:x2]
cv2.imwrite("cropped1_scaled.jpg", cropped1)

# ==================== 4. 第二次裁剪（紧贴产品，用于精确定位） ====================
x_tight, y_tight, w_tight, h_tight = cv2.boundingRect(max_contour)
cropped2 = img[y_tight:y_tight+h_tight, x_tight:x_tight+w_tight]
h_crop2, w_crop2 = cropped2.shape[:2]
cv2.imwrite("cropped2_tight.jpg", cropped2)

# ==================== 5. 精准定位左上角点 ====================
# 思路：用两个长条形 ROI 覆盖上边缘和左边缘，分别提取边缘点，拟合直线求交点。
# ROI 尺寸参数（可根据产品特征调整）
TOP_ROI_HEIGHT = 60      # 水平 ROI 的高度（覆盖上边缘区域）
LEFT_ROI_WIDTH = 60      # 竖直 ROI 的宽度（覆盖左边缘区域）
EXTRA_MARGIN = 30        # ROI 额外向外延伸，确保能包含边缘

# --- 5.1 提取上边缘点（水平 ROI）---
# 水平 ROI 位置：从 y=0 开始，高度 TOP_ROI_HEIGHT，宽度覆盖整个产品宽 + 左右延伸
top_roi = crop_with_padding(cropped2,
                             x=-EXTRA_MARGIN,
                             y=0,
                             w=w_crop2 + 2*EXTRA_MARGIN,
                             h=TOP_ROI_HEIGHT)
# 从上往下扫描找上边缘（产品上方是背景白，产品是黑，第一个黑像素即为边缘）
top_points = find_edge_points(top_roi, direction='vertical', scan_forward=True)
if not top_points:
    print("未找到上边缘点，请调整 ROI 尺寸或阈值")
    exit()
# 上边缘点坐标需要转换回 cropped2 坐标系
# 因为 top_roi 左上角在 cropped2 的 (-EXTRA_MARGIN, 0)
top_pts_cropped = [(x - EXTRA_MARGIN, y) for (x, y) in top_points]
top_y_mean = int(np.mean([p[1] for p in top_pts_cropped]))

# --- 5.2 提取左边缘点（竖直 ROI）---
# 竖直 ROI 位置：从 x=0 开始，宽度 LEFT_ROI_WIDTH，高度覆盖整个产品高 + 上下延伸
left_roi = crop_with_padding(cropped2,
                              x=0,
                              y=-EXTRA_MARGIN,
                              w=LEFT_ROI_WIDTH,
                              h=h_crop2 + 2*EXTRA_MARGIN)
# 从左往右扫描找左边缘
left_points = find_edge_points(left_roi, direction='horizontal', scan_forward=True)
if not left_points:
    print("未找到左边缘点，请调整 ROI 尺寸或阈值")
    exit()
left_pts_cropped = [(x, y - EXTRA_MARGIN) for (x, y) in left_points]
left_x_mean = int(np.mean([p[0] for p in left_pts_cropped]))

# --- 5.3 交点即为精确左上角点 ---
corner_x = left_x_mean
corner_y = top_y_mean
print(f"精密左上角点: ({corner_x}, {corner_y})")

# --- 5.3 提取右边缘点（竖直 ROI，从右向左扫描）---
RIGHT_ROI_WIDTH = 60   # 与 LEFT_ROI_WIDTH 保持一致
right_roi = crop_with_padding(cropped2,
                               x=w_crop2 - RIGHT_ROI_WIDTH,
                               y=-EXTRA_MARGIN,
                               w=RIGHT_ROI_WIDTH,
                               h=h_crop2 + 2*EXTRA_MARGIN)

# 从右向左扫描找右边缘
right_points = find_edge_points(right_roi, direction='horizontal', scan_forward=False)  # 从右向左
if not right_points:
    print("未找到右边缘点，请调整 ROI 尺寸或阈值")
    exit()
# 坐标转换回 cropped2 坐标系（ROI 左上角在 (w_crop2 - RIGHT_ROI_WIDTH, -EXTRA_MARGIN)）
right_pts_cropped = [(x + w_crop2 - RIGHT_ROI_WIDTH, y - EXTRA_MARGIN) for (x, y) in right_points]
right_x_mean = int(np.mean([p[0] for p in right_pts_cropped]))
print(f"右边缘X坐标均值: {right_x_mean}")

# ==================== 6. 基于角点计算测量点 P1、P2 ====================
PIXEL_MM = 0.00625
OFFSET_MM = 4.00
offset_px = int(round(OFFSET_MM / PIXEL_MM))   # 640

# 产品右边缘可类似定位右上角点，但这里简化：仍用图像右边界近似，或也做右边缘检测。
# 若需高精度右边缘，可仿照左边缘在右侧创建 ROI。
# 为了保持代码简洁，此处使用图像右边界作为右边缘近似
right_edge_x = w_crop2 - 1

# 自动计算 P1：左边缘 + Y 向下偏移
p1_x_auto = left_x_mean               # 左边缘X（已经由扫描确定）
p1_y_auto = top_y_mean + offset_px    # 上边缘Y + 640像素

# 自动计算 P2：右边缘 + 相同Y高度
p2_x_auto = right_x_mean              # 右边缘X（刚刚扫描得到）
p2_y_auto = top_y_mean + offset_px    # 与P1同一高度

# ---- 手动覆盖选项（可注释掉自动赋值） ----
# p1_x, p1_y = 0, 800
# p2_x, p2_y = 3500, 800
p1_x, p1_y = p1_x_auto, p1_y_auto
p2_x, p2_y = p2_x_auto, p2_y_auto

print(f"P1 = ({p1_x}, {p1_y})")
print(f"P2 = ({p2_x}, {p2_y})")

# ==================== 7. 在 P1、P2 处提取 ROI 并找边缘 ====================
ROI_HALF = 100
ROI_SIZE = ROI_HALF * 2 + 1

def extract_roi_square(image, cx, cy, half=ROI_HALF, fill=255):
    """ 与之前相同，以 (cx, cy) 为中心裁剪固定大小正方形 """
    return crop_with_padding(image, cx - half, cy - half, ROI_SIZE, ROI_SIZE, fill)

roi_p1 = extract_roi_square(cropped2, p1_x, p1_y)
roi_p2 = extract_roi_square(cropped2, p2_x, p2_y)
cv2.imwrite("roi_p1.jpg", roi_p1)
cv2.imwrite("roi_p2.jpg", roi_p2)

# 在 ROI 中找竖直边缘线段（沿用之前的函数，微小改动使用新函数）
def find_edge_line_in_roi(roi, scan_direction='left_to_right'):
    if len(roi.shape) == 3:
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray_roi = roi
    _, binary_roi = cv2.threshold(gray_roi, 150, 255, cv2.THRESH_BINARY)
    h, w = binary_roi.shape
    edge_points = []
    col_range = range(w) if scan_direction == 'left_to_right' else range(w-1, -1, -1)
    for y in range(h):
        for x in col_range:
            if binary_roi[y, x] == 0:
                edge_points.append((x, y))
                break
    if not edge_points:
        return None, (0, 0)
    cx = int(round(np.mean([p[0] for p in edge_points])))
    cy = int(round(np.mean([p[1] for p in edge_points])))
    return edge_points, (cx, cy)

edge_left, center_left_roi = find_edge_line_in_roi(roi_p1, 'left_to_right')
edge_right, center_right_roi = find_edge_line_in_roi(roi_p2, 'right_to_left')

if edge_left is None or edge_right is None:
    print("ROI 内未找到边缘，请检查 ROI 位置")
    exit()

# 坐标转换到 cropped2
center_left_cropped = (p1_x - ROI_HALF + center_left_roi[0],
                       p1_y - ROI_HALF + center_left_roi[1])
center_right_cropped = (p2_x - ROI_HALF + center_right_roi[0],
                        p2_y - ROI_HALF + center_right_roi[1])

# ==================== 8. 距离测量与公差 ====================
dx = center_right_cropped[0] - center_left_cropped[0]
dy = center_right_cropped[1] - center_left_cropped[1]
distance_px = np.sqrt(dx**2 + dy**2)
distance_mm = distance_px * PIXEL_MM

SPEC_NOMINAL = 21.665
TOLERANCE = 0.05
lower_limit = SPEC_NOMINAL - TOLERANCE
upper_limit = SPEC_NOMINAL + TOLERANCE
status = "✅ 合格" if lower_limit <= distance_mm <= upper_limit else "❌ 不合格"

print(f"FAI29 像素距离: {distance_px:.2f} px, 实际距离: {distance_mm:.4f} mm")
print(f"规格: [{lower_limit:.3f}, {upper_limit:.3f}] mm → {status}")

# ==================== 9. 可视化 ====================
PAD = 200
vis = np.full((h_crop2 + 2*PAD, w_crop2 + 2*PAD, 3), 255, dtype=np.uint8)
vis[PAD:PAD+h_crop2, PAD:PAD+w_crop2] = cropped2

def to_vis(x, y):
    return (x + PAD, y + PAD)

# 画角点十字和边缘线
cv2.drawMarker(vis, to_vis(corner_x, corner_y), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
cv2.line(vis, to_vis(0, corner_y), to_vis(w_crop2, corner_y), (255, 0, 255), 1, cv2.LINE_AA)
cv2.line(vis, to_vis(corner_x, 0), to_vis(corner_x, h_crop2), (255, 0, 255), 1, cv2.LINE_AA)

# 画 ROI 框（绿色）
cv2.rectangle(vis, to_vis(p1_x - ROI_HALF, p1_y - ROI_HALF),
              to_vis(p1_x + ROI_HALF, p1_y + ROI_HALF), (0, 255, 0), 1)
cv2.rectangle(vis, to_vis(p2_x - ROI_HALF, p2_y - ROI_HALF),
              to_vis(p2_x + ROI_HALF, p2_y + ROI_HALF), (0, 255, 0), 1)

# 画边缘点（蓝色）
for (ex, ey) in edge_left:
    cv2.circle(vis, to_vis(p1_x - ROI_HALF + ex, p1_y - ROI_HALF + ey), 1, (255, 0, 0), -1)
for (ex, ey) in edge_right:
    cv2.circle(vis, to_vis(p2_x - ROI_HALF + ex, p2_y - ROI_HALF + ey), 1, (255, 0, 0), -1)

# 画中心点（红色）
cv2.circle(vis, to_vis(center_left_cropped[0], center_left_cropped[1]), 8, (0, 0, 255), -1)
cv2.circle(vis, to_vis(center_right_cropped[0], center_right_cropped[1]), 8, (0, 0, 255), -1)

# 连线（黄色）
cv2.line(vis, to_vis(center_left_cropped[0], center_left_cropped[1]),
         to_vis(center_right_cropped[0], center_right_cropped[1]), (0, 255, 255), 3)

# 标注
cv2.putText(vis, f"Corner({corner_x},{corner_y})", to_vis(corner_x+20, corner_y-20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,255), 1)
cv2.putText(vis, f"FAI29: {distance_mm:.4f} mm {status}",
            to_vis(center_left_cropped[0] + 20, center_left_cropped[1] - 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

cv2.imwrite("fai29_final.jpg", vis)
print("最终结果图已保存为 fai29_final.jpg")