import pkg_resources
import pickle
import arviz as az
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point
import math
import os

def get_scaler(model_path):
    file_name='scaler.pkl'
    file_path=os.path.join(model_path,file_name)
    #resource_path = pkg_resources.resource_filename('guardpy', file_name)
    with open(file_path, 'rb') as file:
        scaler = pickle.load(file)
    return scaler

def get_trace(model_path):
    file_name='trace.nc'
    file_path=os.path.join(model_path,file_name)
    #resource_path = pkg_resources.resource_filename('guardpy', file_name)
    trace=az.from_netcdf(file_path)
    return trace

def moment(data,m):
    mean=np.mean(data)
    std_dev=np.std(data)
    n=len(data)
    mom = (np.sum((data - mean)**m) / n) / (std_dev**m)

    return mom

def moment_transformation(samples,m):
    moments=[]
    moments.append(np.mean(samples))
    moments.append(np.std(samples))
    for i in range(3,m):
        moments.append(moment(samples,i))
    return moments


def Bayesian_inference(x,trace,scaler):
        # Standardize input data
        x_scaled = scaler.transform(x)

        # Extract weight and bias samples
        samples_w = trace.posterior['w'].values.reshape(-1, x.shape[1])
        samples_b = trace.posterior['b'].values.reshape(-1)

        # Linear combination
        linear_comb = np.dot(x_scaled, samples_w.T) + samples_b

        # Logistic function
        pred = 1 / (1 + np.exp(-linear_comb))

        # Average predictions
        mean_pred = np.mean(pred, axis=1)

        return (mean_pred > 0.5).astype(int), mean_pred


def feature_to_layer(layer, feature_id):
    
    feature = layer[layer.index == feature_id]
    return feature


def crosslines_along_line(line_layer, interval_distance, cross_length):
    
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
    # crosslines_gdf.to_file(crosslines_dir, driver='ESRI Shapefile')   
    return crosslines_gdf


def intersecting(crosslines_poly_gdf, segments_gdf):

    intersection = gpd.overlay(crosslines_poly_gdf, segments_gdf, how='intersection')
    return intersection


def road_width_measure(road_map_dir, road_region_poly_dir):
    road_layer = gpd.read_file(road_map_dir)
    road_region_poly = gpd.read_file(road_region_poly_dir)
    # empty_dir(temp_dir)
    id_list = []
    width_list = []
    name_list = []
    samples_dict = {}
    
    for feature in road_layer.itertuples():
        name_list.append(feature.FULLNAME)
        id_list.append(feature.id)
        #feature_layer_dir = os.path.join(temp_dir, f"feature_layer{feature.Index}.shp")
        feature_layer=feature_to_layer(road_layer, feature.Index)
        
        #crossline_dir = os.path.join(temp_dir, f"crossline{feature.Index}.shp")
        crosslines_layer=crosslines_along_line(feature_layer, 0.6, 20)
        
        #intersect_cross_roadregion_dir = os.path.join(temp_dir, f"intersect_crossline_roadregion{feature.Index}.shp")
        cross_roadregion_layer=intersecting(crosslines_layer, road_region_poly)
        
        #cross_roadregion_layer = gpd.read_file(intersect_cross_roadregion_dir)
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
    # csv_path=os.path.join(output_dir,'samples_stats.csv')
    # dataframe.to_csv(csv_path, index=False)
    
    # dict_path=os.path.join(output_dir,'samples.pkl')
    # with open(dict_path, 'wb') as fp:
    #     pickle.dump(samples_dict, fp)

    return samples_dict, dataframe

def merge_attribute(road_map_path,results):
    gdf=gpd.read_file(road_map_path)
    ids=results[0,:]
    labels=results[1,:].astype(int)
    probs=results[2,:]

    attributes_df = pd.DataFrame({
        'id': ids,
        'labels': labels,
        'probs': probs
    }) 

    gdf = gdf.merge(attributes_df, on='id', how='left')
    return gdf