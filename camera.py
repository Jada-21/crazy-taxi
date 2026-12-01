import rclpy
from rclpy.node import Node
from crazy_taxi_msgs.msg import CameraFrame
from cv_bridge import CvBridge
import cv2


class CameraPublisher(Node):
    def __init__(self):
        super().__init__('camera_publisher')
        self.publisher_ = self.create_publisher(CameraFrame, '/camera/image_raw', 10)
        self.timer = self.create_timer(0.1, self.timer_callback)  # 10 FPS
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.br = CvBridge()
        self.frame_id = 0

        if not self.cap.isOpened():
            self.get_logger().error('Failed to open camera with CAP_V4L2')

    def timer_callback(self):
        ret, frame = self.cap.read()
        if ret:
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            msg = CameraFrame()
            msg.image = self.br.cv2_to_imgmsg(frame, encoding='bgr8')
            msg.frame_id = self.frame_id
            self.publisher_.publish(msg)
            self.frame_id += 1
        else:
            self.get_logger().warn('Failed to capture frame')

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
