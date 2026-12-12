import yaml , os 
from pathlib import Path

def create_data_yaml(path_to_classes_txt, path_to_data_yaml):
    
    if not os.path.exists(path_to_classes_txt):
        print("Error in path of classes.txt")
        return
    with open(path_to_classes_txt , 'r') as f:
        classes = []
        for line in f.readlines():
            if len(line.strip()) == 0 : continue
            classes.append(line.strip())
    number_of_classes = len(classes)   
    
    data = {
		'path' : 'D:/MachineLearning/purple_sunbird/yolo_export',
		'train' : 'images/train',
		'val' : 'images/val',
		'nc' : number_of_classes,
		'names' : classes,
	}
    with open(path_to_data_yaml , 'w') as f:
    	yaml.dump(data , f , sort_keys=False)
     
    return 

path_to_classes_txt = 'D:/MachineLearning/purple_sunbird/Bird/classes.txt'
path_to_data_yaml = 'D:/MachineLearning/purple_sunbird/Bird/data.yaml'

create_data_yaml(path_to_classes_txt , path_to_data_yaml)
print("data.yaml created successfully at : " , path_to_data_yaml)
    
