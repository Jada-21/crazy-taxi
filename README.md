# **Crazy Taxi — ROS 2 \+ YOLOv8 Object Detection**

Real-time object detection pipeline running on a Raspberry Pi 4 with Ubuntu 22.04 and ROS 2 Humble. A CSI camera node publishes frames over a custom ROS 2 message, and a YOLOv8 subscriber runs inference to detect buses, semi-trucks, and humans, saving annotated detection snapshots to disk.

# **Repository Structure**

| File | Description |
| :---- | :---- |
| `camera.py` | ROS 2 publisher (`camera_publisher`) capturing 640x480 MJPG frames from `/dev/video0` via `CAP_V4L2` at 10 FPS and publishing `CameraFrame` messages to `/camera/image_raw`. |
| `yolo_sub.py` | ROS 2 subscriber (`yolo_sub`) running custom YOLOv8 (`best.pt`) inference on `/camera/image_raw` with per-class confidence thresholds and saving annotated frames to `~/detections/`. |
| `crazy_taxi_launch.py` | ROS 2 launch file that starts both `camera.py` and `yolo_sub.py` with optional `run_camera` and `run_yolo` flags. |
| `crazytaxi/.../weights/best.pt` | Custom-trained YOLOv8 weights for bus, semi, and human. |

# **Prerequisites**

* **Hardware:** Raspberry Pi 4 with a 15-pin CSI camera module connected to `/dev/video0`  
* **OS / Middleware:** Ubuntu 22.04 \+ ROS 2 Humble  
* **Custom Message Package:** `crazy_taxi_msgs` built in `~/ros2_ws` providing `crazy_taxi_msgs/msg/CameraFrame` (image \+ frame\_id)  
* **Python Dependencies:** `rclpy`, `cv_bridge`, `opencv-python`, `ultralytics`

If `crazy_taxi_msgs` has not been built yet (or after editing `CameraFrame.msg`):

```
cd ~/ros2_ws
colcon build
source ~/ros2_ws/install/setup.bash
```

# **Detection Configuration (`yolo_sub.py`)**

Per-class confidence thresholds prevent false positives while keeping lower-confidence classes responsive:

| Class | Confidence Threshold | Planned Action |
| :---- | :---- | :---- |
| `bus` | 0.20 | Slow / Turn |
| `semi` | 0.25 | Slow / Turn |
| `human` | 0.40 | Stop |

* **Inference resolution:** `imgsz=640`  
* **Saved detections:** Annotated images are saved to `~/detections/det_<count>.jpg` whenever a valid detection occurs.

# **Running the System**

## **1\. Launch Both Nodes (Terminal 1\)**

```
source ~/ros2_ws/install/setup.bash
cd ~/ros2_ws/src/crazy-taxi
ros2 launch ./crazy_taxi_launch.py
```

**Optional Launch Arguments:**

* Run camera only (e.g., if running YOLO on another machine):

```
ros2 launch ./crazy_taxi_launch.py run_yolo:=false
```

* Run YOLO only (no camera attached):

```
ros2 launch ./crazy_taxi_launch.py run_camera:=false
```

## **2\. View Live Camera Feed (Terminal 2\)**

h  
source \~/ros2\_ws/install/setup.bash  
python3 \-c "import rclpy, cv2; from cv\_bridge import CvBridge; from crazy\_taxi\_msgs.msg import CameraFrame; rclpy.init(); n=rclpy.create\_node('view'); br=CvBridge(); n.create\_subscription(CameraFrame, '/camera/image\_raw', lambda m: (cv2.imshow('Camera', br.imgmsg\_to\_cv2(m.image, 'bgr8')), cv2.waitKey(1)), 1); rclpy.spin(n)"

````

**Note — Stopping cleanly:** Always use **Ctrl+C** (not Ctrl+Z) so `camera.py` releases `/dev/video0`.

## Troubleshooting

### "can't open camera by index" / `/dev/video0` busy

If a previous process was paused with Ctrl+Z or crashed, it may still hold `/dev/video0`:

```bash
pkill -9 -f camera.py
pkill -9 -f yolo_sub.py
pkill -9 -f crazy_taxi_launch.py
fuser /dev/video0
```

If `fuser` prints a PID, kill it with `kill -9 <PID>` and relaunch.

## **`/dev/video0` missing or select() timeout**

1. Shut down the Pi cleanly (`sudo shutdown now`) and unplug USB-C power.  
2. Reseat the CSI ribbon cable in the **CAMERA** port (silver contacts facing the HDMI ports, blue tab facing the USB/Ethernet ports) and snap the black clip down.  
3. Boot back up and verify with:

```bash
ls -l /dev/video0
python3 -c "import cv2; c=cv2.VideoCapture(0, cv2.CAP_V4L2); c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); print('opened:', c.isOpened(), 'read:', c.read()[0]); c.release()"
```

## Demo Video
[Watch the Crazy Taxi Pi + YOLOv8 Demo](https://drive.google.com/file/d/172KqK7Wg4rg7Q61_v8NaQovYucxYUyE7/view?usp=sharing)
