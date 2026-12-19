# Прогнозирование продаж 1656 SKU

Итоговый проект по дисциплине **«Методы и алгоритмы машинного обучения»**  
**Преподаватель**: Данил Зитцер

Тюменский государственный университет, 2026

**Авторы:** Романченко Анастасия, Касимов Антон

---

## Задача   

Спрогнозировать месячные продажи 1656 товаров (SKU) на 3 месяца вперёд: **декабрь 2021, январь и февраль 2022**, используя историю с января 2019 по ноябрь 2021.

**Метрика:** WAPE (Weighted Absolute Percentage Error) — чем меньше, тем лучше.

---


### Требования
- Python 3.10+
- **Платформа:** Linux (Ubuntu 20.04+)
- **Альтернатива:** Windows 10/11 (PowerShell 5.1+) или macOS

---

### Инструкция для Linux

```bash
# 1. Клонировать репозиторий
git clone https://github.com/NastyaRomanchenko/mamo-kaggle-2026
cd mamo-kaggle-2026

# 2. Создать виртуальное окружение
python3 -m venv venv
source venv/bin/activate

# 3. Установить зависимости (версии зафиксированы)
pip install -r requirements.txt

# 4. Поместить данные в папку data/
#    Проверяющий кладёт сюда файлы:
#    - data/train.csv  (1656 SKU × 35 месяцев)
#    - data/test.csv   (4968 строк для прогноза)

# 5. Запустить прогноз
python src/pipeline.py

# 6. Результат: results/submission.csv (4968 строк)
```

---

### Инструкция для Windows (PowerShell)

```powershell
# 1. Клонировать репозиторий
git clone https://github.com/NastyaRomanchenko/mamo-kaggle-2026
cd mamo-kaggle-2026

# 2. Создать виртуальное окружение
python -m venv venv

# 3. Активировать окружение
.\venv\Scripts\activate

# Если PowerShell блокирует скрипты, выполните один раз:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 4. Установить зависимости (версии зафиксированы)
pip install -r requirements.txt

# 5. Поместить данные в папку data/
#    Проверяющий кладёт сюда файлы:
#    - data\train.csv  (1656 SKU × 35 месяцев)
#    - data\test.csv   (4968 строк для прогноза)

# 6. Запустить прогноз
python src\pipeline.py

# 7. Результат: results\submission.csv (4968 строк)
```

---

### Время выполнения
- Установка зависимостей: ~1 минута
- Запуск `pipeline.py`: ~10 секунд
- **Итого: менее 3 минут**

---

## Структура репозитория

```
.
├── README.md                    # этот файл
├── REPORT.md                    # подробный отчёт
├── requirements.txt             # зафиксированные версии зависимостей
├── .gitignore                   # игнорируемые файлы
│
├── data/                        # исходные данные (не в Git)
│   ├── train.csv                # история продаж
│   ├── test.csv                 # строки для прогноза
│   └── evaluate_sku.py          # скрипт оценки
│
├── src/                         # воспроизводимые скрипты
│   ├── pipeline.py              # финальный скрипт 
│   └── прочие скрипты            
│
├── notebooks/                   # исследовательские ноутбуки
│   ├── 01_eda.ipynb            # разведочный анализ
│   ├── 02_features.ipynb       # построение признаков
│   ├── 03_model.ipynb          # обучение моделей
│   └── 04_submit.ipynb         # финальный сабмит
│
└── results/                     # сгенерированные файлы (не в Git)
    └── submission.csv           # итоговый файл для Kaggle
```

---

## Технические детали

### Зависимости
Все версии зафиксированы в `requirements.txt`:
```
pandas==2.1.4
numpy==1.26.2
scikit-learn==1.3.2
matplotlib==3.8.2
seaborn==0.13.0
```

---