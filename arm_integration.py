import mujoco
import mujoco.viewer
from xacrodoc import XacroDoc
import time
import numpy as np
import cv2
import os
def reset(m, d, seed):
    # 1. random generator from the seed
    rng = np.random.default_rng(seed)

    # 2. put d back to the XML defaults (time = 0, velocities = 0)
    mujoco.mj_resetData(m, d)

    # 3. arm start pose
    home = [0.0, 0.3, 1.57, 0.0, 0.0, 0.0]
    d.qpos[0:6] = home      # where the joints are now
    d.ctrl[0:6] = home      # where the actuators should hold them
    d.ctrl[6] = 0.05        # gripper open

    # 4. random cube position on the table
    adr = m.jnt_qposadr[m.joint("cube_joint").id]
    x = rng.uniform(0.8, 1.0)
    y = rng.uniform(0.1, 0.2)
    z = 0.45                                   # tabletop 0.40 + half cube 0.025
    d.qpos[adr:adr+7] = [x, y, z, 1, 0, 0, 0]   # position + no rotation

    # 5. let MuJoCo update everything from the new qpos
    mujoco.mj_forward(m, d)

    print("seed", seed, "cube at", d.qpos[adr:adr+3].round(3))

def main():
    try:
        m = mujoco.MjModel.from_xml_path('/assets/scene.xml')

    except Exception as e:
        print("Could not load:", e)
        return
    d = mujoco.MjData(m)

    reset(m,d,seed=0)

    FPS = 30
    steps_per_frame = int(round(1.0 / (FPS * m.opt.timestep)))  # 0.002 s -> 17 steps
    os.makedirs("frames", exist_ok=True)

    renderer = mujoco.Renderer(m, height=480, width=640)
    cam_id = m.camera("front_cam").id
    step = 0
    frame = 0

    fov = m.cam_fovy[cam_id]
    print(f"fov is {fov}")
    fy = (480 / 2) / np.tan(np.radians(fov)/2)
    fx = fy
    cx = (640 - 1) / 2
    cy = (480 - 1) / 2
    k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])


    with mujoco.viewer.launch_passive(m, d) as viewer:
        with viewer.lock():  # set camera once
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id

        while viewer.is_running() and d.time < 30:
            start = time.time()

            mujoco.mj_step(m, d)
            step += 1
            viewer.sync()

            if step % steps_per_frame == 0:  # only at camera rate
                renderer.update_scene(d, camera="front_cam")
                rgb = renderer.render()

                renderer.enable_depth_rendering()
                renderer.update_scene(d, camera="front_cam")
                depth = renderer.render()
                renderer.disable_depth_rendering()

                world_cam_pos=d.cam_xpos[cam_id]
                world_cam_rot=d.cam_xmat[cam_id].reshape(3,3)
                R_cv=world_cam_rot @np.diag([1,-1,-1])
                for i in range(0,5):
                    p_cam=R_cv.T @ (d.site_xpos[m.site(f"check_{i}").id]-world_cam_pos)
                    uv=( k @ p_cam )[:2] / p_cam[2]
                    u, v = uv
                    cv2.drawMarker(rgb, (int(round(u)), int(round(v))), (0, 255, 0), cv2.MARKER_CROSS, 15, 2)
                    '''
                        p_true=d.site_xpos[m.site(f"check_{i}").id]
                        z = depth[int(round(v)), int(round(u))]
                        p_cam_est = z * np.linalg.inv(k) @ np.array([u, v, 1.0])
                        p_est = R_cv @ p_cam_est + world_cam_pos  # back to world
                        err = 1000 * np.linalg.norm(p_est - p_true)
                        print(f"error is {err}")
                    
                    '''
                np.save(f"frames/depth_{frame:04d}.npy", depth)  # metres
                cv2.imwrite(f"frames/rgb_{frame:04d}.png",
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

                print(f"min of depth is ", np.min(depth))
                print(f"max of depth is ", np.max(depth))

                vis = (np.clip((depth - 0.5) / 2.5, 0, 1) * 255).astype(np.uint8)  # 0.5–3 m
                cv2.imshow("rgb", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imshow("depth", vis)
                cv2.waitKey(1)
                frame += 1

            dt = m.opt.timestep - (time.time() - start)
            if dt > 0:
                time.sleep(dt)

    renderer.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
