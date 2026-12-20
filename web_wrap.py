from runny import model, predict_image
import gradio as gr

def process_upload(image_path):
    if image_path is None:
        return "Загрузите картинку"
    # Прогоняем фото через твою функцию
    return predict_image(image_path, model)


# Создаем веб-интерфейс
demo = gr.Interface(
    fn=process_upload,
    inputs=gr.Image(type="filepath", label="Загрузите фото"),
    outputs=gr.Textbox(label="Результат"),
    title="Классификатор мусора",
)

if __name__ == "__main__":
    demo.launch()