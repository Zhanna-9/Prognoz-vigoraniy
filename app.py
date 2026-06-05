import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

# 1. Настройка страницы сайта
st.set_page_config(page_title="Прогноз выгорания", layout="centered")
st.title("📊 Прогнозирование эмоционального истощения учителей")
st.write("Укажите рабочие и личные параметры учителя, чтобы оценить риск профессионального стресса.")

# 2. Генерация демонстрационных данных и обучение модели Logistic Regression
@st.cache_resource
def train_burnout_model():
    # Создаем случайные, но логичные данные для обучения (100 учителей)
    np.random.seed(42)
    n_samples = 100
    
    lessons = np.random.randint(12, 36, n_samples)       # уроков в неделю
    documents = np.random.randint(1, 10, n_samples)       # объем документов (от 1 до 10)
    sleep = np.random.uniform(4.0, 9.0, n_samples)       # время сна (часы)
    experience = np.random.randint(1, 40, n_samples)     # опыт работы (лет)
    
    # Формула зависимости (стресс выше, если много уроков/бумаг и мало сна)
    stress_score = (lessons * 0.1) + (documents * 0.5) - (sleep * 0.8) + (experience * 0.02)
    # Если балл высокий — есть риск истощения (1), иначе — нет (0)
    y = (stress_score > np.median(stress_score)).astype(int)
    
    # Собираем в таблицу
    X = pd.DataFrame({
        'lessons': lessons,
        'documents': documents,
        'sleep': sleep,
        'experience': experience
    })
    
    # Обучаем Логистическую регрессию
    model = LogisticRegression()
    model.fit(X, y)
    return model

model = train_burnout_model()

# 3. Интерфейс: Боковая панель для ввода данных конкретного учителя
st.sidebar.header("Параметры учителя")

lessons_input = st.sidebar.slider("Количество уроков в неделю", min_value=12, max_value=36, value=22)
documents_input = st.sidebar.slider("Объем документов (оценка от 1 до 10)", min_value=1, max_value=10, value=5)
sleep_input = st.sidebar.slider("Время сна (часов в сутки)", min_value=4.0, max_value=9.0, value=7.0, step=0.5)
experience_input = st.sidebar.slider("Опыт работы (лет)", min_value=0, max_value=40, value=10)

# 4. Сбор введенных данных
user_data = pd.DataFrame([[lessons_input, documents_input, sleep_input, experience_input]], 
                         columns=['lessons', 'documents', 'sleep', 'experience'])

st.subheader("Текущие показатели для анализа:")
# Красивое отображение данных в виде карточек
col1, col2, col3, col4 = st.columns(4)
col1.metric("Уроки", f"{lessons_input}/нед")
col2.metric("Документы", f"{documents_input}/10")
col3.metric("Сон", f"{sleep_input} ч")
col4.metric("Стаж", f"{experience_input} л")

# 5. Кнопка расчета прогноза
st.markdown("---")
if st.button("📊 Оценить риск стресса", type="primary"):
    # Получаем предсказание класса (0 или 1)
    prediction = model.predict(user_data)
    # Получаем точную вероятность выгорания в процентах
    probability = model.predict_proba(user_data)[0][1] * 100
    
    st.subheader("Результат анализа:")
    
    if prediction[0] == 1:
        st.error(f"🚨 **Высокий риск профессионального стресса!**")
        st.write(f"Вероятность эмоционального истощения составляет **{probability:.1f}%**. Рекомендуется снизить нагрузку и нормализовать режим сна.")
    else:
        st.success(f"💚 **Низкий риск профессионального стресса.**")
        st.write(f"Вероятность истощения всего **{probability:.1f}%**. Показатели находятся в пределах психологической нормы.")