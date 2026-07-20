#!/usr/bin/env python3
"""
视觉识别系统 — MV-SUA133GC 相机 + best5.onnx 实时目标检测。

用法:
    python3 vision_detect.py              # MV-SUA133GC 相机
    python3 vision_detect.py --conf 0.5   # 置信度阈值 0.5

按键:
    Q / Esc  — 退出
    S        — 截图
    D        — 开关检测框显示
    +/-      — 调节置信度阈值
"""

import argparse
import ctypes
import os
import signal
import sys
import time
from ctypes import (
    POINTER, Structure, c_char, c_float, c_int, c_uint, c_void_p, cdll,
)
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ---- ROS2 ----
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


# ============================================================
# 类别名称 & 颜色映射 (BGR)
# ============================================================
CLASS_NAMES = ["green", "yellow", "white", "1", "2", "3", "4", "5"]

CLASS_COLORS = [
    (0, 255, 0),      # green  — 绿色
    (0, 255, 255),    # yellow — 黄色
    (200, 200, 200),  # white  — 浅灰                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         
    (255, 0, 0),      # 1      — 蓝色
    (0, 140, 255),    # 2      — 橙色
    (255, 0, 255),    # 3      — 品红
    (0, 255, 128),    # 4      — 青绿
    (128, 128, 0),    # 5      — 蓝绿
]
FALLBACK_COLOR = (0, 200, 200)


def get_color(class_id: int) -> tuple:
    if class_id < len(CLASS_COLORS):
        return CLASS_COLORS[class_id]
    return FALLBACK_COLOR


def get_label(class_id: int) -> str:
    if class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id]
    return f"cls{class_id}"


# ============================================================
# 启动前清理旧进程
# ============================================================
def _cleanup_old_processes():
    """杀掉本脚本以外的 vision_detect 旧进程，释放相机"""
    my_pid = os.getpid()
    killed = 0
    for pid_dir in os.listdir("/proc"):
        if not pid_dir.isdigit():
            continue
        try:
            cmdline = open(f"/proc/{pid_dir}/cmdline").read()
            pid = int(pid_dir)
            # 只杀 python 进程，避免误杀包含 vision_detect 字符串的 bash 等
            if (pid != my_pid and "vision_detect.py" in cmdline
                    and cmdline.startswith("python")):
                os.kill(pid, signal.SIGKILL)
                killed += 1
        except (OSError, FileNotFoundError):
            continue
    if killed:
        print(f"[清理] 杀掉 {killed} 个旧 vision_detect 进程")
    time.sleep(0.5)

_cleanup_old_processes()

# ============================================================
# MindVision SDK ctypes 封装
# ============================================================
class _tSdkCameraDevInfo(Structure):
    _fields_ = [
        ("acProductSeries", c_char * 32),
        ("acProductName", c_char * 32),
        ("acFriendlyName", c_char * 32),
        ("acLinkName", c_char * 32),
        ("acDriverVersion", c_char * 32),
        ("acSensorType", c_char * 32),
        ("acPortType", c_char * 32),
        ("acSn", c_char * 32),
        ("uInstance", c_uint),
    ]


class _tSdkFrameHead(Structure):
    _fields_ = [
        ("uiMediaType", c_uint),
        ("uBytes", c_uint),
        ("iWidth", c_int),
        ("iHeight", c_int),
        ("iWidthZoomSw", c_int),
        ("iHeightZoomSw", c_int),
        ("bIsTrigger", c_int),
        ("uiTimeStamp", c_uint),
        ("uiExpTime", c_uint),
        ("fAnalogGain", c_float),
        ("iGamma", c_int),
        ("iContrast", c_int),
        ("iSaturation", c_int),
        ("fRgain", c_float),
        ("fGgain", c_float),
        ("fBgain", c_float),
    ]


CameraHandle = c_int

# ISP 输出格式常量
CAMERA_MEDIA_TYPE_MONO8 = 0x01080001
CAMERA_MEDIA_TYPE_BGR8  = 0x02180015


class MindVisionCamera:
    """MV-SUA133GC 工业相机 (通过 libMVSDK.so)"""

    def __init__(self):
        self._handle = CameraHandle(-1)
        self._sdk = None
        self._opened = False
        self._playing = False

    def open(self) -> bool:
        sdk_paths = [
            "/home/rm/sdk/linuxSDK_V2.1.0.49202602041120/lib/x64/libMVSDK.so",
            os.path.expanduser("~/sdk/linuxSDK_V2.1.0.49202602041120/lib/x64/libMVSDK.so"),
        ]
        sdk_path = None
        for p in sdk_paths:
            if os.path.isfile(p):
                sdk_path = p
                break
        if sdk_path is None:
            print("[MV] 未找到 libMVSDK.so")
            return False

        print(f"[MV] 加载 {sdk_path}")
        self._sdk = cdll.LoadLibrary(sdk_path)

        # ---- 设置函数签名（64位指针必须用 c_void_p，否则 segfault）----
        self._sdk.CameraSdkInit.argtypes = [c_int]
        self._sdk.CameraSdkInit.restype = c_int

        self._sdk.CameraSetDataDirectory.argtypes = [ctypes.c_char_p]
        self._sdk.CameraSetDataDirectory.restype = c_int

        self._sdk.CameraEnumerateDeviceEx.argtypes = []
        self._sdk.CameraEnumerateDeviceEx.restype = c_int

        self._sdk.CameraInitEx.argtypes = [c_int, c_int, c_int, ctypes.POINTER(CameraHandle)]
        self._sdk.CameraInitEx.restype = c_int

        self._sdk.CameraPlay.argtypes = [CameraHandle]
        self._sdk.CameraPlay.restype = c_int

        self._sdk.CameraStop.argtypes = [CameraHandle]
        self._sdk.CameraStop.restype = c_int

        self._sdk.CameraUnInit.argtypes = [CameraHandle]
        self._sdk.CameraUnInit.restype = c_int

        self._sdk.CameraSetIspOutFormat.argtypes = [CameraHandle, c_uint]
        self._sdk.CameraSetIspOutFormat.restype = c_int

        self._sdk.CameraGetImageBuffer.argtypes = [CameraHandle,
            ctypes.POINTER(_tSdkFrameHead), ctypes.POINTER(ctypes.c_void_p), c_uint]
        self._sdk.CameraGetImageBuffer.restype = c_int

        self._sdk.CameraImageProcess.argtypes = [CameraHandle,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_tSdkFrameHead)]
        self._sdk.CameraImageProcess.restype = c_int

        self._sdk.CameraReleaseImageBuffer.argtypes = [CameraHandle, ctypes.c_void_p]
        self._sdk.CameraReleaseImageBuffer.restype = c_int

        # 初始化 SDK（1=中文）
        ret = self._sdk.CameraSdkInit(1)
        if ret != 0:
            print(f"[MV] CameraSdkInit 失败: {ret}")
            return False

        # 设置数据目录
        data_dir = os.path.dirname(sdk_path)
        self._sdk.CameraSetDataDirectory(data_dir.encode())

        # 枚举设备
        num = self._sdk.CameraEnumerateDeviceEx()
        print(f"[MV] 发现 {num} 台设备")
        if num <= 0:
            print("[MV] 未发现相机")
            return False

        # 初始化相机（0=第一台, -1=上次参数, -1=上次参数组）
        ret = self._sdk.CameraInitEx(0, -1, -1, ctypes.byref(self._handle))
        if ret != 0:
            print(f"[MV] CameraInitEx 失败: {ret}")
            return False

        # 设置 ISP 输出为 BGR8（与 C++ 原版一致）
        self._sdk.CameraSetIspOutFormat(self._handle, c_uint(CAMERA_MEDIA_TYPE_BGR8))

        # ---- 白平衡校正（解决 MV 相机偏蓝冷调问题）----
        self._sdk.CameraSetWbMode.argtypes = [CameraHandle, c_int]
        self._sdk.CameraSetWbMode.restype = c_int
        self._sdk.CameraSetGain.argtypes = [CameraHandle, c_int, c_int, c_int]
        self._sdk.CameraSetGain.restype = c_int

        # 1) 开启自动白平衡（默认是手动模式且从未校准 → 画面偏蓝）
        self._sdk.CameraSetWbMode(self._handle, 1)  # 1=auto
        # 2) 微调增益：实测 R/B=0.52，适当提红压蓝
        self._sdk.CameraSetGain(self._handle, 115, 100, 85)

        # 预分配处理缓冲区（1280x1024x3）
        self._buf_size = 1280 * 1024 * 3
        self._process_buf = (ctypes.c_uint8 * self._buf_size)()

        self._opened = True
        print(f"[MV] 相机已打开 (handle={self._handle.value})")
        return True

    def start_stream(self) -> bool:
        if not self._opened:
            return False
        ret = self._sdk.CameraPlay(self._handle)
        if ret != 0:
            print(f"[MV] CameraPlay 失败: {ret}")
            return False
        self._playing = True
        print("[MV] 取流开始")
        return True

    def stop_stream(self) -> None:
        if self._playing:
            self._sdk.CameraStop(self._handle)
            self._playing = False

    def close(self) -> None:
        if self._playing:
            self.stop_stream()
        if self._opened:
            self._sdk.CameraUnInit(self._handle)
            self._opened = False

    def grab_frame(self, timeout_ms: int = 500) -> np.ndarray | None:
        """抓取一帧，返回 BGR numpy 数组；超时返回 None。
        使用 CameraGetImageBuffer + CameraImageProcess（含完整 ISP 管线）。"""
        if not self._playing:
            return None

        # 获取原始帧
        frame_head = _tSdkFrameHead()
        raw_ptr = ctypes.c_void_p(0)
        ret = self._sdk.CameraGetImageBuffer(
            self._handle,
            ctypes.byref(frame_head),
            ctypes.byref(raw_ptr),
            c_uint(timeout_ms),
        )
        if ret != 0 or not raw_ptr.value:
            return None

        # ISP 处理 → BGR8
        ret = self._sdk.CameraImageProcess(
            self._handle,
            raw_ptr,
            ctypes.cast(self._process_buf, ctypes.c_void_p),
            ctypes.byref(frame_head),
        )
        # 释放原始 buffer
        self._sdk.CameraReleaseImageBuffer(self._handle, raw_ptr)

        if ret != 0:
            return None

        w, h = frame_head.iWidth, frame_head.iHeight
        size = w * h * 3
        # 用 as_array 包装整个 buffer 再切片，避免 ctypes 切片产生 Python list
        full = np.ctypeslib.as_array(self._process_buf)
        bgr = full[:size].reshape(h, w, 3).copy()
        return bgr


class OpenCVCamera:
    """OpenCV 普清相机（/dev/video0 等）"""

    def __init__(self, index: int = 0):
        self._index = index
        self._cap = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            print(f"[CV] 无法打开 /dev/video{self._index}")
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        w = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"[CV] 相机已打开 /dev/video{self._index}  {w:.0f}x{h:.0f}")
        return True

    def start_stream(self) -> bool:
        return True

    def stop_stream(self) -> None:
        pass

    def close(self) -> None:
        if self._cap:
            self._cap.release()

    def grab_frame(self, timeout_ms: int = 500) -> np.ndarray | None:
        ret, frame = self._cap.read()
        return frame if ret else None


# ============================================================
# YOLO 检测器
# ============================================================
class YoloDetector:
    def __init__(self, model_path: str, conf_threshold: float = 0.35,
                 iou_threshold: float = 0.2, input_size: int = 640):
        self.conf_th = conf_threshold
        self.iou_th = iou_threshold
        self.input_size = input_size

        print(f"[模型] 加载 {model_path} ...")
        self.session = ort.InferenceSession(model_path)

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        print(f"  输入: {inp.name} shape={inp.shape}")

        out = self.session.get_outputs()[0]
        self.output_name = out.name
        print(f"  输出: {out.name} shape={out.shape}")

        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        dummy_out = self.session.run([self.output_name], {self.input_name: dummy})[0]
        out_dim1 = dummy_out.shape[1]
        self.num_classes = out_dim1 - 4
        print(f"  类别数: {self.num_classes}  ({out_dim1} = {self.num_classes} + 4)")
        print(f"  置信度: {self.conf_th}  IOU: {self.iou_th}")

        self._last_infer_ms = 0.0

    @property
    def last_infer_ms(self) -> float:
        return self._last_infer_ms

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img, self._pp = self._letterbox(img, (self.input_size, self.input_size))
        img = img.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0)
        return img

    def _letterbox(self, img: np.ndarray, new_shape: tuple) -> tuple:
        h, w = img.shape[:2]
        nh, nw = new_shape
        scale = min(nw / w, nh / h)
        nw_, nh_ = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw_, nh_))
        pad_w, pad_h = nw - nw_, nh - nh_
        pad_l, pad_t = pad_w // 2, pad_h // 2
        padded = cv2.copyMakeBorder(resized, pad_t, pad_h - pad_t,
                                    pad_l, pad_w - pad_l,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return padded, (pad_l, pad_t, scale)

    def detect(self, frame: np.ndarray) -> list:
        blob = self.preprocess(frame)
        pad_l, pad_t, scale = self._pp
        t0 = time.perf_counter()
        outputs = self.session.run([self.output_name], {self.input_name: blob})
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return self._postprocess(outputs[0], frame.shape[:2], pad_l, pad_t, scale)

    def _postprocess(self, output: np.ndarray, frame_shape: tuple,
                     pad_l: int, pad_t: int, scale: float) -> list:
        fh, fw = frame_shape
        output = np.transpose(output[0])
        boxes_raw = output[:, :4]
        scores = output[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        mask = confidences >= self.conf_th
        boxes_raw, confidences, class_ids = boxes_raw[mask], confidences[mask], class_ids[mask]
        if len(boxes_raw) == 0:
            return []
        cx, cy, w, h = boxes_raw[:, 0], boxes_raw[:, 1], boxes_raw[:, 2], boxes_raw[:, 3]
        x1 = np.clip(((cx - w / 2) - pad_l) / scale, 0, fw)
        y1 = np.clip(((cy - h / 2) - pad_t) / scale, 0, fh)
        x2 = np.clip(((cx + w / 2) - pad_l) / scale, 0, fw)
        y2 = np.clip(((cy + h / 2) - pad_t) / scale, 0, fh)
        boxes_nms = np.stack([x1, y1, x2, y2], axis=1)
        keep = self._nms(boxes_nms, confidences, self.iou_th)
        results = []
        for i in keep:
            results.append({
                'bbox': (int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])),
                'class_id': int(class_ids[i]),
                'confidence': float(confidences[i]),
                'label': get_label(int(class_ids[i])),
            })
        return results
                                                         
    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list:
        if len(boxes) == 0:
            return []
        _x1, _y1, _x2, _y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (_x2 - _x1 + 1) * (_y2 - _y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(_x1[i], _x1[order[1:]])
            yy1 = np.maximum(_y1[i], _y1[order[1:]])
            xx2 = np.minimum(_x2[i], _x2[order[1:]])
            yy2 = np.minimum(_y2[i], _y2[order[1:]])
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(iou <= iou_threshold)[0] + 1]
        return keep


# ============================================================
# 主程序
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="视觉识别 — MV-SUA133GC / OpenCV + best5.onnx")
    parser.add_argument("--camera", default="mv", choices=["mv", "cv"],
                        help="相机类型: mv=MV-SUA133GC, cv=OpenCV普清相机")
    parser.add_argument("--model", default="best5.onnx", help="ONNX 模型路径")
    parser.add_argument("--conf", type=float, default=0.35, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IOU 阈值")
    parser.add_argument("--size", type=int, default=640, help="模型输入尺寸")
    args = parser.parse_args()

    # 切换到脚本所在目录
    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)

    model_path = args.model
    if not Path(model_path).is_file():
        print(f"[错误] 模型文件不存在: {model_path}")
        sys.exit(1)

    # ---- 1. 加载检测器 ----
    detector = YoloDetector(model_path, conf_threshold=args.conf,
                            iou_threshold=args.iou, input_size=args.size)

    # ---- 2. 打开相机 ----
    if args.camera == "mv":
        cam = MindVisionCamera()
    else:
        cam = OpenCVCamera()

    if not cam.open():
        print("[错误] 相机打开失败")
        sys.exit(1)
    cam.start_stream()

    # ---- 3. 显示窗口 ----
    win_name = "Vision — MV-SUA133GC + best5.onnx"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    # ---- 3.5 ROS2 发布 ----
    rclpy.init()
    ros_node = Node("vision_detect")
    det_pub = ros_node.create_publisher(String, "detections", 10)
    print("[ROS2] /detections topic 已创建")

    # ---- 4. 主循环 ----
    show_det = True
    conf_th = args.conf
    detector.conf_th = conf_th

    print("\n[按键] Q/Esc=退出  S=截图  D=开关检测框  +/-=调阈值\n")

    fps_timer = time.perf_counter()
    fps_count = 0
    fps_display = 0.0
    running = True

    while running and rclpy.ok():
        frame = cam.grab_frame(timeout_ms=200)
        if frame is None:
            continue

        # 推理
        results = detector.detect(frame)

        # 发布 ROS2 检测结果
        # 同类别只保留置信度最高的结果
        if results:
            best_per_class = {}
            for d in results:
                cid = d["class_id"]
                if cid not in best_per_class or d["confidence"] > best_per_class[cid]["confidence"]:
                    best_per_class[cid] = d
            results = list(best_per_class.values())

            ros_data = [{"label": d["label"], "x": (d["bbox"][0] + d["bbox"][2]) / 2.0}
                        for d in results]
            msg = String()
            msg.data = json.dumps(ros_data)
            det_pub.publish(msg)

        # 画框
        if show_det:
            for d in results:
                x1, y1, x2, y2 = d['bbox']
                color = get_color(d['class_id'])
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                txt = f"{d['label']} {d['confidence']:.0%}"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                label_y = max(y1 - 4, th + 4)
                cv2.putText(frame, txt, (x1, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # FPS
        fps_count += 1
        now = time.perf_counter()
        elapsed = now - fps_timer
        if elapsed >= 1.0:
            fps_display = fps_count / elapsed
            fps_count = 0
            fps_timer = now

        # 信息叠加
        cv2.putText(frame, f"FPS: {fps_display:.0f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Infer: {detector.last_infer_ms:.0f}ms", (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        class_counts = {}
        for d in results:
            cid = d['class_id']
            class_counts[cid] = class_counts.get(cid, 0) + 1
        count_str = ", ".join(f"{get_label(k)}:{v}" for k, v in sorted(class_counts.items()))
        cv2.putText(frame, f"Det: {len(results)}  [{count_str}]", (10, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(frame, f"conf={conf_th:.2f}", (10, 106),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.imshow(win_name, frame)

        # ROS2 spin（发布消息 + 检查 shutdown）
        rclpy.spin_once(ros_node, timeout_sec=0)

        # 键盘
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27:
            running = False
        elif key == ord('s') or key == ord('S'):
            fname = f"screenshot_{int(time.time())}.png"
            cv2.imwrite(fname, frame)
            print(f"[截图] {fname}")
        elif key == ord('d') or key == ord('D'):
            show_det = not show_det
            print(f"[检测框] {'显示' if show_det else '隐藏'}")
        elif key == ord('=') or key == ord('+'):
            conf_th = min(1.0, conf_th + 0.05)
            detector.conf_th = conf_th
            print(f"[置信度] {conf_th:.2f}")
        elif key == ord('-') or key == ord('_'):
            conf_th = max(0.05, conf_th - 0.05)
            detector.conf_th = conf_th
            print(f"[置信度] {conf_th:.2f}")

    # ---- 5. 清理 ----
    ros_node.destroy_node()
    rclpy.shutdown()
    cam.stop_stream()
    cam.close()
    cv2.destroyAllWindows()
    print("[退出]")


if __name__ == "__main__":
    main()