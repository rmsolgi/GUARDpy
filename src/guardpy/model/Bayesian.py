from guardpy.model import utils
import numpy as np
import os
import matplotlib.pyplot as plt

class GUARDModel:
    def __init__(self,model_path):
        self.model_dir=model_path
        self.scaler=utils.get_scaler(model_path)
        self.trace=utils.get_trace(model_path)
    
    def inference(self,samples):
        momement_num=6
        x_list=[]
        for s in samples:
            if s.ndim!=1:
                raise KeyError('each sample must be 1D array')
            x_list.append(utils.moment_transformation(s,momement_num))
        x=np.array(x_list)

        labels,probs=utils.Bayesian_inference(x,self.trace,self.scaler)

        return labels, probs


    def run(self,road_map_path, segmented_path):
        samples_dict, dataframe=utils.road_width_measure(road_map_path,segmented_path)
        
        indices=[]
        samples=[]
        for k in samples_dict.keys():
            if len(samples_dict[k]>=50):
                indices.append(int(k))
                samples.append(samples_dict[k])
        labels, probs= self.inference(samples)
        indices_array=np.array(indices)
        # results=np.transpose(np.vstack([indices_array.astype(int),labels.astype(int),probs]))
        results=np.vstack([indices_array,labels,probs])
        gdf=utils.merge_attribute(road_map_path,results)
        return results, gdf



if __name__=='__main__':
    
    road_map=r"C:\Users\Ryan\Docs\GUARDpy\data\road_lines_sbco_clipped.geojson"
    road_region=r"C:\Users\Ryan\Docs\GUARDpy\data\road_region_poly.shp"
    model_path=r"C:\Users\Ryan\Docs\GUARDpy\lib\models\Bayesian_10k"
    output_dir=r"C:\Users\Ryan\Docs\GUARDpy\output"
    output_layer_path=os.path.join(output_dir,'classified_roads.shp')
    guard_model=GUARDModel(model_path)
    results, gdf= guard_model.run(road_map,road_region)
    gdf.to_file(output_layer_path, driver='ESRI Shapefile')
   
