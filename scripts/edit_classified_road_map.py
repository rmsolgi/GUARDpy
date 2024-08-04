import geopandas as gpd
import os
import utils

if __name__=='__main__':
    root_path=utils.get_root_path()
    classified_road_map_path=os.path.join(root_path,'output','classified_roads.shp')
    gdf = gpd.read_file(classified_road_map_path)
    # gdf['gtruth'] = gdf['Sampled'].apply(lambda x: 'g1' if x == 1 else ('g2' if x == 2 else None))
    # gdf.to_file(classified_road_map_path, driver='ESRI Shapefile')
    narrow_count = gdf[gdf['labels'] == 1].shape[0]
    wide_count = gdf[gdf['labels'] == 0].shape[0]
    print('narrow count', narrow_count)
    print('wide count', wide_count)
    print('percentage narrow', narrow_count/(narrow_count+wide_count))
    confidence_95 = gdf[gdf['probs'] >= 0.95].shape[0]
    print('95 confidence', confidence_95)
    confidence_90 = gdf[gdf['probs'] >= 0.90].shape[0]
    print('90 confidence', confidence_90)



