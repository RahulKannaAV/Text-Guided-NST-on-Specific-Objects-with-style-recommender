import streamlit as st
from style_name_recognizer import extract_style_details, get_similar_labels
from segment_instances import extract_segmented_instances
from PIL import Image

st.title("Multi-object style transfer")
st.set_page_config(layout="wide")

image_upload = st.file_uploader("Upload the Content Image file",
                                type=["png", "jpg", "jpeg"],
                                width=400)

styling_prompt = st.text_input("Enter the style prompt")

space_co, img_co, space_co = st.columns([2, 6, 2])
if image_upload is not None:
    with img_co:
        st.image(image_upload,
              caption=image_upload.name,
              width=512)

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
                             width=512)
                        st.text(f"Detections: {detection_results[segment_captions[idx + temp]]["detections"]}")
                    temp += 1

if styling_prompt.strip():
    user_sentences = extract_style_details(styling_prompt)
    print(user_sentences)
    available_styles = ['tanjore', 'madhubani', 'warli', 'ravi varma']
    closest_labels = [val for val in get_similar_labels(user_sentences, available_styles)]

    print(closest_labels)
    st.write(f"Your prompt: {styling_prompt}. Closest matching style : {closest_labels}")
    # img = Image.open(image_upload)
