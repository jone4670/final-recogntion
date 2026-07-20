#!/usr/bin/env python3
"""
主排序流程：先执行豆子排序，等待下位机回复"1"后再执行数字排序。

用法:
    conda activate yolov11
    source /opt/ros/humble/setup.bash
    python master_sorter.py
"""
import json
import time
from collections import Counter

import rclpy
import serial
from rclpy.node import Node
from std_msgs.msg import String


DURATION = 3.0
BEAN_CLASSES = {"green", "yellow", "white"}
BEAN_MAP = {"green": "1", "yellow": "2", "white": "3"}   # 豆子→数字映射
NUMBER_CLASSES = {"1", "2", "3", "4", "5"}

SERIAL_PORT = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
SERIAL_BAUD = 115200
REPLY_TIMEOUT = 5.0


class SorterNode(Node):
    def __init__(self):
        super().__init__("master_sorter")
        self.sub = self.create_subscription(String, "detections", self.on_detections, 10)
        self.pub_bean = self.create_publisher(String, "bean_order", 10)
        self.pub_number = self.create_publisher(String, "number_order", 10)
        self._target_classes = set()    # 当前阶段的目标类别
        self.orders = []                # 收集到的排序字符串
        self.frame_count = 0
        self._active = False            # 是否正在收集

    def on_detections(self, msg: String):
        if not self._active:
            return
        self.frame_count += 1
        try:
            dets = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        frame_items = {}
        for d in dets:
            label = d["label"]
            if label in self._target_classes:
                x = float(d["x"])
                if label not in frame_items or x < frame_items[label]:
                    frame_items[label] = x

        count = len(frame_items)
        if self._target_classes == BEAN_CLASSES:
            if count == 0:
                return
        else:  # NUMBERS
            if count <= 3:
                return

        sorted_items = sorted(frame_items.items(), key=lambda item: item[1])

        if self._target_classes == NUMBER_CLASSES:
            if count == 4:
                right = sorted_items
            elif count == 5:
                right = sorted_items[1:]  # 去最左
            else:
                return
            order_str = "".join(name for name, _ in right)
        else:
            # 豆子：映射为 1/2/3
            order_str = "".join(BEAN_MAP[name] for name, _ in sorted_items)

        self.orders.append(order_str)

    def start_collect(self, target_classes: set):
        self._target_classes = target_classes
        self.orders.clear()
        self.frame_count = 0
        self._active = True

    def stop_collect(self):
        self._active = False
        return list(self.orders)


def collect_frames(node: SorterNode, target_classes: set) -> list:
    node.start_collect(target_classes)
    deadline = time.perf_counter() + DURATION
    while rclpy.ok() and time.perf_counter() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    return node.stop_collect()


def compute_bean_result(orders: list, node: SorterNode) -> str | None:
    """豆子：投票取最高频"""
    if not orders:
        return None
    # 排除不全的帧
    max_len = max(len(o) for o in orders)
    full = [o for o in orders if len(o) == max_len]
    dropped = len(orders) - len(full)
    if dropped > 0:
        node.get_logger().info(f"豆子: 排除 {dropped} 帧不完整 (需{max_len}类)")

    counter = Counter(full)
    best = counter.most_common(1)[0][0]
    total = sum(counter.values())
    node.get_logger().info(f"豆子投票 ({len(counter)}种, {total}帧):")
    for o, c in counter.most_common():
        pct = c / total * 100
        m = " ←" if o == best else ""
        node.get_logger().info(f"  {o}: {c}次 ({pct:.0f}%){m}")
    return best


def compute_number_result(orders: list, node: SorterNode) -> str | None:
    """数字：右侧4个投票 + 排除法补最左"""
    if not orders:
        return None

    counter = Counter(orders)
    best_right4 = counter.most_common(1)[0][0]
    total = sum(counter.values())
    node.get_logger().info(f"数字投票 (右侧4个, {len(counter)}种, {total}帧):")
    for o, c in counter.most_common():
        pct = c / total * 100
        m = " ←" if o == best_right4 else ""
        node.get_logger().info(f"  {o}: {c}次 ({pct:.0f}%){m}")

    missing = NUMBER_CLASSES - set(best_right4)
    leftmost = missing.pop() if len(missing) == 1 else sorted(missing)[0]
    result = leftmost + best_right4
    node.get_logger().info(f"排除法: 最左={leftmost}, 完整={result}")
    return result


def wait_for(ser: serial.Serial, expected: str, timeout: float, node: SorterNode) -> bool:
    """等待串口收到指定字符串"""
    deadline = time.perf_counter() + timeout
    buf = ""
    while time.perf_counter() < deadline:
        if ser.in_waiting:
            chunk = ser.read(ser.in_waiting).decode(errors="replace")
            buf += chunk
            print(chunk, end="", flush=True)
            if expected in buf:
                return True
            # 防止 buf 无限增长
            if len(buf) > 1024:
                buf = buf[-512:]
        rclpy.spin_once(node, timeout_sec=0.02)
    return False


def run_phase(ser: serial.Serial, node: SorterNode, name: str,
              target_classes: set, compute_fn, pub) -> bool:
    """运行一个排序阶段，返回是否成功"""
    print(f"\n{'='*40}")
    print(f"阶段: {name}")
    print(f"{'='*40}")

    while rclpy.ok():
        print(f"--- 识别 {DURATION}s ---")
        orders = collect_frames(node, target_classes)
        result = compute_fn(orders, node)

        if result is None:
            node.get_logger().warn(f"{name}: 无有效结果")
            msg = String(); msg.data = "none"; pub.publish(msg)
            ser.write(b"none\n")
            print(f"串口: none")
            continue

        # 发送
        msg = String(); msg.data = result; pub.publish(msg)
        ser.write((result + "\n").encode())
        print(f"串口发送: {result}")

        # 等回复
        print(f"等待下位机回复 ({REPLY_TIMEOUT}s)...")
        reply_buf = ""
        deadline = time.perf_counter() + REPLY_TIMEOUT
        while time.perf_counter() < deadline:
            if ser.in_waiting:
                chunk = ser.read(ser.in_waiting).decode(errors="replace")
                reply_buf += chunk
                if "\n" in reply_buf:
                    break
            time.sleep(0.02)
        reply = reply_buf.strip()

        if not reply:
            node.get_logger().warn("下位机无回复，重试")
            ser.write(b"0\n")
            continue

        print(f"[下位机] {reply}")

        if reply == result:
            node.get_logger().info("校验一致 → 发1")
            ser.write(b"1\n")
            return True
        else:
            node.get_logger().warn(f"不一致: 发送={result}, 收到={reply} → 发0重试")
            ser.write(b"0\n")


def main():
    rclpy.init()

    try:
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=0.1)
        print(f"串口: {SERIAL_PORT} @ {SERIAL_BAUD}")
    except serial.SerialException as e:
        print(f"串口失败: {e}")
        rclpy.shutdown()
        return

    node = SorterNode()

    # ===== 阶段1: 豆子排序 =====
    success = run_phase(ser, node, "豆子排序",
                        BEAN_CLASSES, compute_bean_result, node.pub_bean)
    if not success:
        print("豆子阶段失败")
        ser.close()
        node.destroy_node()
        rclpy.shutdown()
        return

    # ===== 阶段2: 等串口收"1" =====
    print(f"\n{'='*40}")
    print("等待下位机发 '1' ...")
    print(f"{'='*40}")
    if not wait_for(ser, "1", 30.0, node):
        node.get_logger().warn("超时未收到'1'，仍然继续数字阶段")

    # ===== 阶段3: 数字排序 =====
    run_phase(ser, node, "数字排序",
              NUMBER_CLASSES, compute_number_result, node.pub_number)

    ser.close()
    node.destroy_node()
    rclpy.shutdown()
    print("[完成]")


if __name__ == "__main__":
    main()