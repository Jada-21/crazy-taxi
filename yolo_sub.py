import os
import rclpy
import cv2
from rclpy.node import Node
from crazy_taxi_msgs.msg import CameraFrame
from cv_bridge import CvBridge
from ultralytics import YOLO

MODEL_PATH = os.path.expanduser(
    '~/ros2_ws/src/crazy-taxi/crazytaxi/'
    'newtrain-20261127T155256Z-1-001/newtrain/weights/best.pt')
SAVE_DIR = os.path.expanduser('~/detections')

CLASS_CONF = {
    'bus': 0.2,
    'semi': 0.25,
    'human': 0.4,
}


class YoloSub(Node):
    def __init__(self):
        super().__init__('yolo_sub')
        self.bridge = CvBridge()
        self.model = YOLO(MODEL_PATH)
        os.makedirs(SAVE_DIR, exist_ok=True)
        self.count = 0
        self.create_subscription(CameraFrame, '/camera/image_raw',
                                 self.image_callback, 1)

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg.image, desired_encoding='bgr8')
        result = self.model(frame, imgsz=640, conf=min(CLASS_CONF.values()), verbose=False)[0]

        labels = []
        keep_indices = []
        for i, box in enumerate(result.boxes):
            name = self.model.names[int(box.cls[0])]
            score = float(box.conf[0])
            if score >= CLASS_CONF.get(name, 0.4):
                labels.append(f'{name} ({score:.2f})')
                keep_indices.append(i)

        if labels:
            self.get_logger().info(f'Frame {msg.frame_id} - Detected: {labels}')
            self.count += 1
            if self.count % 1 == 0:
                result.boxes = result.boxes[keep_indices]
                cv2.imwrite(f'{SAVE_DIR}/det_{self.count}.jpg', result.plot())

        detected_names = [l.split(' ')[0] for l in labels]
        if 'human' in detected_names:
            pass  # TODO: stop
        elif 'bus' in detected_names or 'semi' in detected_names:
            pass  # TODO: slow/turn


def main():
    rclpy.init()
    node = YoloSub()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
