import habitat_sim
import cv2
import numpy as np
import quaternion
import os

def make_cfg():
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = "/home/rueyday/habitat-data/replica_cad/stages/Stage_v3_sc0_staging.glb"
    sim_cfg.enable_physics = False
    sim_cfg.gpu_device_id = -1  # Use CPU rendering
    
    # Define RGB Sensor
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "color_sensor"
    rgb_spec.resolution = [480, 640]
    rgb_spec.position = np.array([0.0, 1.5, -0.7])
    rgb_spec.orientation = np.array([0, 0.0, 0.0])
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    
    # Define Depth Sensor
    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth_sensor"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [480, 640]
    depth_spec.position = np.array([0.0, 1.5, -0.7])
    depth_spec.orientation = np.array([0, 0.0, 0.0])
    
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_spec, depth_spec]
    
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

try:
    sim = habitat_sim.Simulator(make_cfg())
    agent_state = sim.get_agent(0).get_state()
    agent_state = sim.get_agent(0).get_state()
    q = quaternion.from_rotation_vector(np.array([-np.pi/2, 0.0, 0.0]))
    agent_state.rotation = q
    sim.get_agent(0).set_state(agent_state)
    print("Simulator loaded successfully!")
except Exception as e:
    print(f"Error loading scene: {e}")
    import traceback
    traceback.print_exc()
    exit()

print("="*50)
print("W: Move forward")
print("A/D: Turn left/right (Yaw)")
print("Q/E: Roll left/right")
print("R/F: Look up/down (Pitch)")
print("="*50 + "\n")

try:
    while True:
        obs = sim.get_sensor_observations()
        
        # Process RGB
        rgb = obs["color_sensor"][:, :, :3]
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        # Process Depth
        depth = obs["depth_sensor"]
        depth_norm = np.clip(depth / 5.0, 0, 1) * 255
        depth_viz = cv2.applyColorMap(depth_norm.astype(np.uint8), cv2.COLORMAP_JET)
        
        # Stack horizontally
        display = np.hstack((rgb_bgr, depth_viz))
        cv2.imshow("Habitat-Sim Teleop", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('w'): 
            sim.step("move_forward")
        elif key == ord('a'): 
            sim.step("turn_left")
        elif key == ord('d'): 
            sim.step("turn_right")
        elif key == ord('r'):
            sim.step("look_up")
        elif key == ord('f'):
            sim.step("look_down")

except KeyboardInterrupt:
    print("\nInterrupted by user")
except Exception as e:
    print(f"\nError during rendering: {e}")
    import traceback
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()
    sim.close()
    print("Simulator closed")
