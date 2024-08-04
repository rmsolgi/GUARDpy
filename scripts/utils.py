

from scipy.stats import ks_2samp
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point
import math
import pickle
import os


# def moment(data,m):
#     mean=np.mean(data)
#     std_dev=np.std(data)
#     n=len(data)
#     mom = (np.sum((data - mean)**m) / n) / (std_dev**m)

#     return mom


def read_dataset(path):
    with open(path, 'rb') as f:
        dataset = pickle.load(f)
    return dataset

# def kolmogorov_Smirnov_test(original_data,synthetic_data):
#     stat, p_value = ks_2samp(original_data.flatten(), synthetic_data.flatten())
#     return stat, p_value
    


def kolmogorov_smirnov_test(original_data, synthetic_data):
    num_features = original_data.shape[1]
    stats = []
    p_values = []

    for feature_index in range(num_features):
        original_feature = original_data[:, feature_index]
        
        # If synthetic data is larger, sample it to match the size of the original data
        if len(synthetic_data) > len(original_data):
            synthetic_feature = np.random.choice(synthetic_data[:, feature_index], size=len(original_feature), replace=False)
        else:
            synthetic_feature = synthetic_data[:, feature_index]

        stat, p_value = ks_2samp(original_feature, synthetic_feature)
        stats.append(stat)
        p_values.append(p_value)
        
    return stats, p_values
  

def get_root_path():
    script_directory = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_directory, '..'))
    return project_root


def save_confusion_matrix(model_dir, save_name, y_actual, y_pred):
    cm = confusion_matrix(y_actual, y_pred)
    fig = plt.figure(figsize=(6, 6))
    ConfusionMatrixDisplay(cm).plot()
    plt.title(save_name + ' Confusion Matrix')
    train_confusion_plot_path=os.path.join(model_dir, save_name+'_confusion_plot.png')
    plt.savefig(train_confusion_plot_path, dpi=350)
    plt.close(fig)


def save_matrics(model_dir, save_name, y_actual, y_pred):
        precision = precision_score(y_actual, y_pred, average='binary')
        recall = recall_score(y_actual, y_pred, average='binary')
        f1 = f1_score(y_actual, y_pred, average='binary')
        accuracy = accuracy_score(y_actual, y_pred)


        metrics_path=os.path.join(model_dir,save_name+'_metrics.pkl')

        metrics = {
        save_name: {
                'precision': precision,
                'recall': recall,
                'f1_score':f1,
                'accuracy': accuracy,
        },
        }
        with open(metrics_path, 'wb') as file:
                pickle.dump(metrics,file)







def feature_to_layer(road_map_dir, feature_layer_dir, feature_id):
    layer = gpd.read_file(road_map_dir)
    feature = layer[layer.index == feature_id]
    feature.to_file(feature_layer_dir, driver='ESRI Shapefile')

def empty_dir(dir):
    for f in os.listdir(dir):
        os.remove(os.path.join(dir, f))



def crosslines_along_line(line_dir, crosslines_dir, interval_distance, cross_length):
    line_layer = gpd.read_file(line_dir)
    crosslines = []

    for line in line_layer.geometry:
        length = line.length
        num_segments = int(length / interval_distance)

        for i in range(num_segments + 1):
            point_0 = line.interpolate(i * interval_distance)
            
            if i < num_segments:
                point_1 = line.interpolate((i + 1) * interval_distance)
            else:
                point_1 = line.interpolate(i * interval_distance - 0.001)
            
            dx = point_1.x - point_0.x
            dy = point_1.y - point_0.y
            segment_length = math.sqrt(dx**2 + dy**2)

            # Normalize the direction vector (dx, dy)
            if segment_length == 0:
                continue  # Avoid division by zero
            
            dx /= segment_length
            dy /= segment_length
            
            # Calculate perpendicular direction
            perp_dx = -dy
            perp_dy = dx
            
            # Create two points along the perpendicular direction
            new_point_1 = Point(point_0.x + perp_dx * cross_length / 2, point_0.y + perp_dy * cross_length / 2)
            new_point_2 = Point(point_0.x - perp_dx * cross_length / 2, point_0.y - perp_dy * cross_length / 2)
            
            new_line = LineString([new_point_1, new_point_2])
            crosslines.append(new_line)

    # Create GeoDataFrame with CRS from line_layer
    crosslines_gdf = gpd.GeoDataFrame(geometry=crosslines, crs=line_layer.crs)
    crosslines_gdf.to_file(crosslines_dir, driver='ESRI Shapefile')   

# def crosslines_along_line(line_dir, crosslines_dir, interval_distance, cross_length, degree):
#     line_layer = gpd.read_file(line_dir)
#     crosslines = []

#     for line in line_layer.geometry:
#         length = line.length
#         num_segments = int(length / interval_distance)

#         for i in range(num_segments + 1):
#             point_0 = line.interpolate(i * interval_distance)
#             point_1 = line.interpolate(i * interval_distance + 0.001)
            
#             rotated_point_1_x = math.cos(math.radians(degree)) * (point_1.x - point_0.x) - math.sin(math.radians(degree)) * (point_1.y - point_0.y) + point_0.x
#             rotated_point_1_y = math.cos(math.radians(degree)) * (point_1.y - point_0.y) + math.sin(math.radians(degree)) * (point_1.x - point_0.x) + point_0.y
            
#             if (rotated_point_1_x - point_0.x) != 0:
#                 slope = (rotated_point_1_y - point_0.y) / (rotated_point_1_x - point_0.x)
#                 new_point_1_x = point_0.x + (cross_length ** 2 / (1 + slope ** 2)) ** 0.5
#                 new_point_1_y = point_0.y + slope * (new_point_1_x - point_0.x)
#                 new_point_2_x = point_0.x - (cross_length ** 2 / (1 + slope ** 2)) ** 0.5
#                 new_point_2_y = point_0.y - slope * (new_point_2_x - point_0.x)
#             else:
#                 new_point_1_x = point_0.x
#                 new_point_1_y = point_0.y + cross_length
#                 new_point_2_x = point_0.x
#                 new_point_2_y = point_0.y - cross_length

#             new_point_1 = Point(new_point_1_x, new_point_1_y)
#             new_point_2 = Point(new_point_2_x, new_point_2_y)
#             new_line = LineString([new_point_1, new_point_2])
#             crosslines.append(new_line)

#     crosslines_gdf = gpd.GeoDataFrame(geometry=crosslines, crs=line_layer.crs)
#     crosslines_gdf.to_file(crosslines_dir,driver='ESRI Shapefile')


def intersecting(crossline_dir, segments_dir, intersect_dir):
    crosslines_poly_gdf = gpd.read_file(crossline_dir)
    segments_gdf = gpd.read_file(segments_dir)
    intersection = gpd.overlay(crosslines_poly_gdf, segments_gdf, how='intersection')
    intersection.to_file(intersect_dir, driver='ESRI Shapefile')

def road_width_measure(road_map_dir, road_region_poly_dir, temp_dir, output_dir):
    road_layer = gpd.read_file(road_map_dir)
    
    empty_dir(temp_dir)
    id_list = []
    width_list = []
    name_list = []
    samples_dict = {}
    
    for feature in road_layer.itertuples():
        name_list.append(feature.FULLNAME)
        id_list.append(feature.id)
        feature_layer_dir = os.path.join(temp_dir, f"feature_layer{feature.Index}.shp")
        feature_to_layer(road_map_dir, feature_layer_dir, feature.Index)
        
        crossline_dir = os.path.join(temp_dir, f"crossline{feature.Index}.shp")
        crosslines_along_line(feature_layer_dir, crossline_dir, 0.6, 20)
        
        intersect_cross_roadregion_dir = os.path.join(temp_dir, f"intersect_crossline_roadregion{feature.Index}.shp")
        intersecting(crossline_dir, road_region_poly_dir, intersect_cross_roadregion_dir)
        
        cross_roadregion_layer = gpd.read_file(intersect_cross_roadregion_dir)
        length_list = [line.length for line in cross_roadregion_layer.geometry if line.crosses(feature.geometry)]
        length_array = np.array(length_list)
        width_list.append(length_array)
        
        samples_dict[str(feature.id)] = length_array
    
    statistics = {
        'id': id_list,
        'name': name_list,
        'mean': [np.mean(arr) if arr.size > 0 else None for arr in width_list],
        'min': [np.min(arr) if arr.size > 0 else None for arr in width_list],
        'max': [np.max(arr) if arr.size > 0 else None for arr in width_list],
    }
    
    dataframe = pd.DataFrame(statistics)
    csv_path=os.path.join(output_dir,'samples_stats_id.csv')
    dataframe.to_csv(csv_path, index=False)
    
    dict_path=os.path.join(output_dir,'samples_id.pkl')
    with open(dict_path, 'wb') as fp:
        pickle.dump(samples_dict, fp)