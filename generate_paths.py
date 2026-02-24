import math
from matplotlib import pyplot as plt
import numpy as np
from Param import INTO_LANE_2_MID
from Param import LEFT_LANE, INTO_LANE_0, INTO_LANE_1, INTO_LANE_2


def generate_points(P0, P1, P2, resolution=0.01):
    """
    Generate points along a quadratic Bezier curve defined by control points P0, P1, P2.
    P0: Start point (tuple)
    P1: Control point (tuple)
    P2: End point (tuple)
    resolution: Distance between generated points (meters)
    """
    # Calculate the total length of the curve to determine how many points to generate
    def bezier(t):
        return (1-t)**2 * np.array(P0) + 2*(1-t)*t*np.array(P1) + t**2 * np.array(P2)
    points = []
    for t in np.arange(0, 1 + resolution, resolution):
        point = bezier(t)
        if (point[0]<LEFT_LANE[1][0] and point[0]> INTO_LANE_0[0]):
            points.append(tuple(point))
    return sorted(points, key=lambda x: x[0], reverse=True) 


def solve_for_t(P0, P1, P2, target_x):
    """
    Given a target x-coordinate, solve for the corresponding t parameter on the quadratic Bezier curve.
    """
    # Coefficients for the quadratic equation At^2 + Bt + C = 0
    A = P0[0] - 2*P1[0] + P2[0]
    B = -2*P0[0] + 2*P1[0]
    C = P0[0] - target_x
    
    discriminant = B**2 - 4*A*C
    if discriminant < 0:
        return None  # No real solutions
    sqrt_disc = np.sqrt(discriminant)
    
    t1 = (-B + sqrt_disc) / (2*A)
    t2 = (-B - sqrt_disc) / (2*A)
    
    # Check which t is in the valid range [0, 1]
    if 0 <= t1 <= 1 and 0 <= t2 <= 1:
        return [t1,t2]
    elif 0 <= t2 <= 1:
        return [t2]
    elif 0 <= t1 <= 1:
        return [t1]
    else:
        return None  # No valid solution in [0, 1]

if __name__ == "__main__":
    # Generate paths for each lane
    Start = LEFT_LANE[1]
    Control = INTO_LANE_2_MID
    End = INTO_LANE_2
    coordinates = []
    x_cord = []
    y_cord = []
    counter = 0
    for x in range(int(math.floor(Start[0]))*10, int(math.ceil(End[0]))*10-30, - 1):
        t = solve_for_t(Start, Control, End, x/10)
        if t is not None:
            for t_i in t:
                point = (1-t_i)**2 * np.array(Start) + 2*(1-t_i)*t_i*np.array(Control) + t_i**2 * np.array(End)
                if point[1] <= End[1] and point[1] >= Start[1]:
                    tan_angle = (2*(1-t_i)*(Control[1]-Start[1]) + 2*t_i*(End[1]-Control[1])) / (2*(1-t_i)*(Control[0]-Start[0]) + 2*t_i*(End[0]-Control[0]))
                    angle = math.atan2(tan_angle, 1) * 180 / math.pi
                    dist = 0
                    if counter > 0:
                        dist = coordinates[-1][3] + math.sqrt((point[0]-coordinates[-1][0])**2 + (point[1]-coordinates[-1][1])**2)
                    else: 
                        dist = math.sqrt((point[0]-Start[0])**2 + (point[1]-Start[1])**2)


                    coordinates.append([point[0], point[1], angle, dist])
                    counter += 1
                    x_cord.append(point[0])
                    y_cord.append(point[1])

    f = open("lane_2_path.txt", "a")
    for coord in coordinates:
        f.write(f"{coord[0]},{coord[1]},{coord[2]},{coord[3]}\n")
    f.close()


    plt.figure(figsize=(10, 10))

    # Plot the acceleration history
    plt.plot(x_cord, y_cord, 'b-', label='Generated Path')
    plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)

    # Add labels and limits
    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.title('Generated Path for Lane 2')
    plt.grid(True)
    plt.legend()
    plt.show()




    
                    

            
        
