import habitat_sim
import cv2
import numpy as np
import quaternion
import os

def save_current_data(obs, state, count, folder="collected_data"):
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    # Save RGB (Fixing color for OpenCV)
    rgb = obs["color_sensor"][:, :, :3]
    cv2.imwrite(f"{folder}/rgb_{count:03d}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    
    # Save Raw Depth (meters)
    depth = obs["depth_sensor"]
    np.save(f"{folder}/depth_{count:03d}.npy", depth)
    
    # Save Pose (Pos + Quat)
    pos = state.position
    rot = state.rotation
    pose_array = np.array([pos[0], pos[1], pos[2], rot.w, rot.x, rot.y, rot.z])
    np.savetxt(f"{folder}/pose_{count:03d}.txt", pose_array)
    
    print(f"✓ Saved pair {count} at {pos}")

def make_cfg():
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = "/home/rueyday/habitat-data/replica_cad/stages/Stage_v3_sc0_staging.glb"
    sim_cfg.enable_physics = False
    
    # **KEY FIX**: Set GPU device to -1 for CPU and don't require RGBA
    sim_cfg.gpu_device_id = -1
    sim_cfg.create_renderer = True
    sim_cfg.requires_textures = True
    
    # Sensor positions fixed at your -0.7 offset
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "color_sensor"
    rgb_spec.resolution = [480, 640]
    rgb_spec.position = np.array([0.0, 1.5, -0.7])
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    
    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth_sensor"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [480, 640]
    depth_spec.position = np.array([0.0, 1.5, -0.7])
    
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_spec, depth_spec]
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)),
        "turn_left": habitat_sim.agent.ActionSpec("turn_left", habitat_sim.agent.ActuationSpec(amount=10.0)),
        "turn_right": habitat_sim.agent.ActionSpec("turn_right", habitat_sim.agent.ActuationSpec(amount=10.0)),
    }
    
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

# --- Initialization ---
sim = habitat_sim.Simulator(make_cfg())
agent = sim.get_agent(0)

# YOUR FIX: Apply the -90 degree pitch immediately
agent_state = agent.get_state()
q_down = quaternion.from_rotation_vector(np.array([-np.pi/2, 0.0, 0.0]))
agent_state.rotation = q_down
agent.set_state(agent_state)

print("="*50)
print("WASD: Move/Turn | SPACE: Save RGB-D Pair | ESC: Quit")
print("="*50)

count = 0
try:
    while True:
        obs = sim.get_sensor_observations()
        
        # Display Logic
        rgb = obs["color_sensor"][:, :, :3]
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        depth = obs["depth_sensor"]
        depth_viz = cv2.applyColorMap((np.clip(depth/5.0, 0, 1)*255).astype(np.uint8), cv2.COLORMAP_JET)
        
        cv2.imshow("Habitat-Sim Data Collection", np.hstack((rgb_bgr, depth_viz)))
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27: break
        elif key == ord('w'): sim.step("move_forward")
        elif key == ord('a'): sim.step("turn_left")
        elif key == ord('d'): sim.step("turn_right")
        elif key == ord(' '):
            save_current_data(obs, agent.get_state(), count)
            count += 1

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()
    sim.close()