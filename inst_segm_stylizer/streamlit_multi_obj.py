import streamlit as st
from style_name_recognizer import extract_style_details, get_similar_labels
from segment_instances import extract_segmented_instances
from PIL import Image
import torch
from torchvision.transforms import v2
import random
from pathlib import Path
from AdaAttN.util_functions import tensor2im
from AdaAttN.nst_module import NST

CUSTOM_TRANSFORM = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Resize((512, 512)),
])

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

st.title("Multi-object style transfer")
st.set_page_config(layout="wide")

image_upload = st.file_uploader("Upload the Content Image file",
                                type=["png", "jpg", "jpeg"],
                                width=400)

styling_prompt = st.text_input("Enter the style prompt")

space_co, img_co, space_co = st.columns([2, 6, 2])
WIDTH, HEIGHT = 512, 512
if image_upload is not None:
    with img_co:
        st.image(image_upload,
              caption=image_upload.name,
              width=300)
        uploaded_img = Image.open(image_upload)
        WIDTH, HEIGHT = uploaded_img.size


        notif_text = st.empty()
        notif_text.text("Extracting instances from the Content Image")
        
        detection_results = extract_segmented_instances(image_upload)


        segment_captions = list(detection_results.keys())
        num_img = 2
        notif_text.empty()
        for idx in range(0, len(segment_captions), num_img):
            cols = st.columns(num_img)

            temp = 0
            for col in cols:
                with col:
                    if(idx+temp < len(segment_captions)):
                        st.image(image=detection_results[segment_captions[idx + temp]]["segmented_image"],
                             caption=segment_captions[idx + temp],
                             width=400)
                        st.text(f"Detections: {detection_results[segment_captions[idx + temp]]["detections"]}")
                    temp += 1

if styling_prompt.strip():
    user_sentences = extract_style_details(styling_prompt)
    print(user_sentences)
    available_styles = ['tanjore', 'madhubani', 'warli', 'ravi_varma', 'ajanta_ellora']
    closest_labels = [val for val in get_similar_labels(user_sentences, available_styles)]

    print(closest_labels)
    st.write(f"Your prompt: {styling_prompt}. Closest matching style : {closest_labels}")
    # img = Image.open(image_upload)
    # Take one of the picture from the style folder
    STYLE_PATH = Path("style_images")

    selected_style_folder = STYLE_PATH / closest_labels[0]
    image_list = list(selected_style_folder.glob("*.jpeg"))

    print(image_list)
    picked_img = random.choice(image_list)

    s_space1, s_imgcol,s_space2 = st.columns([2, 6, 2])
    with s_imgcol:  
        st.image(image=Image.open(str(picked_img)),
             caption=closest_labels[0],
             width=400)

    if image_upload is not None and len(image_list) > 0:
        content_img = Image.open(image_upload)
        style_img = Image.open(str(picked_img))

        content_tensor = CUSTOM_TRANSFORM(content_img).unsqueeze(dim=0).to(DEVICE)
        style_tensor = CUSTOM_TRANSFORM(style_img).unsqueeze(dim=0).to(DEVICE)

        print(content_tensor.shape, style_tensor.shape)

        nst_model = NST().to(DEVICE)
        
        nst_model.eval()
        with torch.no_grad():
            stylized_result = nst_model(content_tensor, style_tensor)
            RESIZE_TRANSFORM = v2.Resize((400, 400))
            resized_styles = RESIZE_TRANSFORM(stylized_result)

            stylized_img = tensor2im(resized_styles)
            stylized_pil = Image.fromarray(stylized_img)

            
            res_space1, res_imgcol, res_space2 = st.columns([2, 6, 2])
            if stylized_pil is not None:
                with res_imgcol:
                    st.image(image=stylized_pil,
                     caption="Stylized version of Original Image",
                     width=400)

            print(stylized_result.shape)

        print(detection_results)
        stylized_seg_list = []

        for label in detection_results:
            seg_image = detection_results[label]["segmented_image"]
            seg_image_rgb = seg_image.convert("RGB")
            seg_image_alpha = seg_image.getchannel("A").resize((512, 512))
            seg_image_tensor = CUSTOM_TRANSFORM(seg_image_rgb).unsqueeze(dim=0).to(DEVICE)
            stylize_text = st.empty()

            stylize_text.text(f"Stylizing segment {label}")

            nst_model.eval()
            with torch.no_grad():
                stylized_segment = nst_model(seg_image_tensor, style_tensor)

                stylized_segment_img = tensor2im(stylized_segment)
                stylized_segment_pil = Image.fromarray(stylized_segment_img)
                
                stylized_segment_pil.putalpha(seg_image_alpha)

                stylized_seg_list.append(stylized_segment_pil)

            stylize_text.empty()
        
        num_style_cols = 2
        for i in range(0, len(stylized_seg_list), num_style_cols):
            style_cols = st.columns(num_style_cols)

            temp = 0
            for col in style_cols:
                with col:
                    if(i+temp < len(segment_captions)):
                        st.image(image=stylized_seg_list[i+temp],
                            caption=f"Stylized {segment_captions[i + temp]}",
                            width=400)
                temp += 1
        


                

