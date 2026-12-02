import supervision as sv
import numpy as np
import requests as req
import matplotlib.pyplot as plt
from rfdetr import RFDETRSegSmall
from PIL import Image
from rfdetr.assets.coco_classes import COCO_CLASSES

model = RFDETRSegSmall()
img_url = "https://media.roboflow.com/dog.jpg"

"""
detections = model.predict(img_url, threshold=0.8)

labels = [f"{COCO_CLASSES[class_id]}" for class_id in detections.class_id]

annotated_image = sv.MaskAnnotator().annotate(detections.metadata["source_image"], detections)
annotated_image = sv.LabelAnnotator().annotate(annotated_image, detections, labels)

print(annotated_image.shape, detections.mask.shape)



down_img = req.get(img_url)
with open("dog.jpg", "wb") as d:
    d.write(down_img.content)

copy_img = Image.open("dog.jpg").convert('RGBA')
copy_img_np = np.array(copy_img)
print(type(copy_img_np))

for i in range(len(detections.mask[0])):
    for j in range(len(detections.mask[0][i])):
        if detections.mask[0][i][j] == False:
            copy_img_np[i][j][:3] = 255
            copy_img_np[i][j][-1] = 0

transparent_dog = Image.fromarray(copy_img_np)
transparent_dog.save("dog_only.png")
# print(np.unique(detections.mask, return_counts=True))
#plt.imshow(annotated_image)
"""
def extract_segmented_instances(img_url):
    obj_dict = dict()
    det_dict = dict()

    img_data = Image.open(img_url)
    detections = model.predict(img_data, threshold=0.7)

    labels = [f"{COCO_CLASSES[class_id]}" for class_id in detections.class_id]

    annotated_image = sv.MaskAnnotator().annotate(detections.metadata["source_image"], detections)
    annotated_image = sv.LabelAnnotator().annotate(annotated_image, detections, labels)

    for instance_id in range(len(detections.class_id)):

        if detections.data["class_name"][instance_id] not in obj_dict:
            obj_dict[detections.data["class_name"][instance_id]] = 1
        else:
            obj_dict[detections.data["class_name"][instance_id]] += 1

        copy_img = img_data.convert('RGBA')
        copy_img_np = np.array(copy_img)

        for i in range(len(detections.mask[instance_id])):
            for j in range(len(detections.mask[instance_id][i])):
                if detections.mask[instance_id][i][j] == False:
                    copy_img_np[i][j][:3] = 255
                    copy_img_np[i][j][-1] = 0

        det_dict[f"{labels[instance_id]}_{obj_dict[labels[instance_id]]}"] = {"detections": detections.xyxy[instance_id],
                                                                              "segmented_image": Image.fromarray(copy_img_np)}
        
        transparent_instance = Image.fromarray(copy_img_np)
        transparent_instance.save(f"extracted_instances/{labels[instance_id]}_{obj_dict[labels[instance_id]]}_only.png")

    return det_dict

"""
detection_results = extract_segmented_instances("input_images/sofa2.jpg")
print(detection_results)
"""