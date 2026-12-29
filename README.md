# Language-guided-robotic-manipulation
This repository is a simulated arm that follows a written instruction, identifies the right object in an RGB-D image and moves it to a specified location. Compare a classical controller with two learned policies under identical conditions on a laptop CPU.

## Current status
The classical controller can pick up a cube and put it back down.
The arm finds the cube with the depth camera.
It solves the inverse kinematics in closed form.
Then it runs a fixed pick-and-place sequence.

Language input and object detection are not built yet.
The learned policies are not built yet either.

## Repository layout
| File | Purpose |
|---|---|
| `arm_integration.py` | Main script. It runs the simulation, the camera and the pick-and-place controller. |
| `IK_calc.py` | Kinematics module with DH parameters, forward kinematics and inverse kinematics. |
| `assets/robot.xml` | MuJoCo model of the arm. It is generated from the xacro files. |
| `assets/*.xacro` | Source description of the arm and the gripper. |
| `assets/scene.xml` | Scene with the robot, a table, a red cube, the camera and the actuators. |
| `Dockerfile`, `run_docker.sh` | Container with MuJoCo, OpenCV, PyTorch and Stable-Baselines3. |
| `frames/` | RGB and depth images saved by the camera during a run. |

## Setup
Build the image once.
```bash
docker build -t mujoco-rl:latest --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) .
```

Start the simulation inside the container.
```bash
./run_docker.sh python arm_integration.py
```

You can also run it outside Docker.
Install the packages from `requirements.txt` first.
```bash
pip install -r requirements.txt
python arm_integration.py
```

The viewer opens with the view of the front camera.
A run lasts 30 simulated seconds.
Every camera frame is saved to `frames/` as `rgb_XXXX.png` and `depth_XXXX.npy`.

## How it works

### The arm
The arm has six revolute joints and a parallel gripper.
Joint 1 turns the arm around the vertical axis.
Joints 2 and 3 act as shoulder and elbow.
Joints 4, 5 and 6 form a spherical wrist.
Their three axes meet in one point.

### Kinematics in `IK_calc.py`
`DH_calc()` reads `assets/robot.xml`.
It finds every joint axis at the zero pose.
It turns these axes into a standard Denavit-Hartenberg table.

| Joint | a (m) | alpha (rad) | d (m) | theta offset (rad) |
|---|---|---|---|---|
| 1 | 0 | −π/2 | 0.60 | 0 |
| 2 | 0.60 | 0 | 0 | −π/2 |
| 3 | 0 | π/2 | 0 | π/2 |
| 4 | 0 | −π/2 | 0.60 | 0 |
| 5 | 0 | π/2 | 0 | 0 |
| 6 | 0 | 0 | 0.15 | 0 |

`FK_calc(q)` returns the 4×4 pose of the tool centre point.
The tool centre point sits between the fingers, 0.10 m past the hand.

`IK_calc(pose, q_seed)` returns the six joint angles for a pose.
It solves the problem in closed form.
It finds up to eight solutions.
It checks each one with the forward kinematics.
It drops solutions outside the joint limits.
It returns the solution closest to `q_seed`.

The pose can take three forms.
It can be a 4×4 matrix.
It can be a position with a MuJoCo quaternion, `[x, y, z, qw, qx, qy, qz]`.
It can be a position only, `[x, y, z]`.
Then the gripper points straight down.
An unreachable pose raises a `ValueError`.

The DH forward kinematics matches MuJoCo to about 1e-15 on 2000 random joint configurations.

### Vision
The camera renders an RGB image and a depth image 30 times per second.
The script projects the cube centre into the image.
It reads the depth at that pixel.
It turns the pixel and the depth back into a world position.

The depth hits the face of the cube that looks at the camera.
So the script moves the point 5 cm further along the camera ray.
That gives the cube centre.

For now the pixel still comes from the true cube position.
A real detector will replace this step later.

### Controller
The controller runs a fixed sequence of phases.

| Phase | Gripper target | Gripper |
|---|---|---|
| `above` | 20 cm above the cube | open |
| `down` | cube centre | open |
| `close` | cube centre | closed |
| `lift` | 20 cm above the cube | closed |
| `place` | back to the cube centre | closed |
| `open` | cube centre | open |
| `up` | 20 cm above the cube | open |

The cube position is frozen when `down` starts.
During the descent the fingers hide the cube from the camera.

The arm moves to the next phase when every joint is within 0.01 rad of its goal.
Each phase also lasts at least 0.5 s.
This gives the fingers time to open or close.

The IK runs at the camera rate.
The joint targets move toward the IK goal at most 1 rad/s.
This avoids jerky motion that would knock the cube over.
Gravity compensation cancels the weight of the arm.
Without it the shoulder sags by about 0.13 rad.

### Actuators
Each joint has a position actuator in `assets/scene.xml`.
`kp` sets how hard it pulls the joint toward its target.
The gripper uses `kp="1000"` to hold the cube.
The gripper control is 0 when open and 0.05 when closed.
The scene ignores contact between the base and the shoulder.

## Next steps
- Detect the cube in the RGB image instead of projecting the true position.
- Read the target object and location from a written instruction.
- Place the cube at a location other than where it was picked up.
- Train the two learned policies and compare them with the classical controller.
