import os
import utils

def measure_width(road_map_path,segmented_poly_path):
    script_directory = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_directory, '..'))
    
    output_dir = os.path.join(project_root, "output")
    os.makedirs(output_dir, exist_ok=True)

    lib_dir = os.path.join(project_root, "lib")
    os.makedirs(lib_dir, exist_ok=True)

    temp_dir = os.path.join(lib_dir, "temp")
    os.makedirs(temp_dir, exist_ok=True)


    utils.road_width_measure(road_map_path,segmented_poly_path,temp_dir, lib_dir)
    

if __name__=='__main__':
    script_directory = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_directory, '..'))
    
    data_directory = os.path.join(project_root, "data")
    road_map_path = os.path.join(data_directory, "road_lines_sbco_clipped.geojson")
    segments_path= os.path.join(data_directory, "road_region_poly.shp")
    measure_width(road_map_path,segments_path)






