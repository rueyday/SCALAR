import habitat_sim
import cv2
import numpy as np
import quaternion
from habitat_pipeline import extract_3d_lines, run_registration, find_matches

# ... [Keep your make_cfg() function here] ...
def make_cfg():
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = "/home/rueyday/habitat-data/replica_cad/stages/Stage_v3_sc0_staging.glb"
    sim_cfg.enable_physics = False
    sim_cfg.gpu_device_id = -1  # Use CPU rendering
    
    # Define RGB Sensor
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "color_sensor"
    rgb_spec.resolution = [480, 640]
    rgb_spec.position = np.array([0.0, 1.5, 0.0])
    rgb_spec.orientation = np.array([0.0, 0.0, 0.0])
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    
    # Define Depth Sensor
    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth_sensor"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [480, 640]
    depth_spec.position = np.array([0.0, 1.5, 0.0])
    depth_spec.orientation = np.array([0.0, 0.0, 0.0])
    
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_spec, depth_spec]
    
    # Define available actions
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
        "look_up": habitat_sim.agent.ActionSpec(
            "look_up", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
        "look_down": habitat_sim.agent.ActionSpec(
            "look_down", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
    }
    
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

sim = habitat_sim.Simulator(make_cfg())
spec = sim.get_agent(0).agent_config.sensor_specifications[0]

# Storage for Reference Frame
ref_obs = None
ref_lines = []

print("CONTROLS:")
print("SPACE: Set Reference Frame")
print("ENTER: Register Current View to Reference")

while True:
    obs = sim.get_sensor_observations()
    rgb = cv2.cvtColor(obs["color_sensor"][:, :, :3], cv2.COLOR_RGB2BGR)
    
    # 1. Extract Live Lines
    live_lines = extract_3d_lines(obs, spec)
    
    # Draw Live Lines
    for l in live_lines:
        x1, y1, x2, y2 = l["2d"]
        cv2.line(rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 2. If we have a reference, show matching
    display = rgb
    if ref_obs is not None:
        ref_rgb = cv2.cvtColor(ref_obs["color_sensor"][:, :, :3], cv2.COLOR_RGB2BGR)
        # Find matches for visualization
        m_ref, m_src = find_matches(ref_lines, live_lines)
        cv2.putText(ref_rgb, f"REF - Matches: {len(m_ref)}", (10, 30), 1, 1, (0,255,0), 2)
        display = np.hstack((ref_rgb, rgb))

    cv2.imshow("Grassmann Registration Test", display)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '): # SPACE: Capture Reference
        ref_obs = obs
        ref_lines = live_lines
        print("✓ Reference Frame Captured")

    elif key == 13: # ENTER: Run Registration
        if ref_obs is not None:
            print("Registering...")
            R_est, t_est = run_registration(ref_lines, live_lines)
            if R_est is not None:
                print(f"ESTIMATED T: {t_est}")
                print(f"ESTIMATED R (Euler): {quaternion.from_rotation_matrix(R_est)}")

    # ... [Keep your movement keys W, A, S, D etc.] ...
    elif key == ord('x'): break

sim.close()