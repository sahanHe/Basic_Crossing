import numpy as np

#### ==== SIMULATION & CONTROLLER PARAMETERS ==== ###

CTRL_VEHICLE_ID = "t_0"  # ego vehicle id
INCOMING_EDGE = "E1"  # Edge approaching intersection
OUTGOING_EDGE = "-E0.59"  # Edge leaving intersection (opposite side)
JUNCTION_ID = "Junction"  # Intersection junction id
SAFE_DIST = 10.0              # Meters (Minimum gap allowed)

# ==== MPC Parameters ====
dt = 0.1                     # Time Step (s)                      
n_steps = 20                        # Planning Horizon
d_vals = np.linspace(-60, 60, 241)  # State Space: Distance
v_vals = np.linspace(0, 10, 81)     # State Space: Velocity
a_vals = np.linspace(-2, 2, 9)      # Action Space: Acceleration

# Fixed Goal: The end of the control zone on the other side
TARGET_D = -50.0 

# Weights
W_a= 1000.0     # Penalty: Jerk or Acceleration change
W_v = 1000.0     # Penalty: Velocity change
W_f = 1000.0    # Penalty: Deviation from TARGET_D at end of horizon 
W_prog = 500.0   # Reward: Progress towards goal
W_collision = 30000.0  # Penalty: Collision


#lane parameters
LEFT_LANE = ((-6.08, -60.41), (-6.11, -16.32))
INTO_LANE_0 = (-21.33, -1.11)
INTO_LANE_1 = (-21.33, 2.09)
INTO_LANE_2 = (-21.33, 5.29)


INTO_LANE_2_MID = (-11.19, 0.97)
