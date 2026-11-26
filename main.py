import os
import sys
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageOps

PANEL_WIDTH = 245

IMAGE_MAX_WIDTH = 510
IMAGE_MAX_HEIGHT = 390

HIST_WIDTH = 510
HIST_HEIGHT = 125


def to_gray(image):
    if image.ndim == 2:
        return image.copy()
    # Берем значения каждого канала каждого пикселя
    red = image[:, :, 0].astype(np.float32)
    green = image[:, :, 1].astype(np.float32)
    blue = image[:, :, 2].astype(np.float32)
    # И теперь с учетом вклада каждого цвета в яркость пикселя
    # вычисляем саму яркость (у зеленого больший вклад в яркость)

    gray = (
            0.299 * red +
            0.587 * green +
            0.114 * blue
    )

    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def to_pil(image):
    """
    Преобразует внутренний формат программы RGB в формат Pillow RGB.
    Для серого изображения используется режим L
    """

    if image.ndim == 2:
        return Image.fromarray(image, mode="L")

    return Image.fromarray(
        image,
        mode="RGB"
    )


def from_pil(pil_image):
    """
    Преобразует изображение Pillow в массив NumPy
    """

    if pil_image.mode in ("RGBA", "LA", "P"):

        pil_image = pil_image.convert("RGBA")

        # Создаём белый фон
        background = Image.new(
            "RGBA",
            pil_image.size,
            (255, 255, 255, 255)
        )

        # Накладываем изображение на белый фон
        pil_image = Image.alpha_composite(
            background,
            pil_image
        )

        # Удаляем альфа-канал
        pil_image = pil_image.convert("RGB")

    elif pil_image.mode == "L":
        pass

    elif pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Преобразуем изображение в массив NumPy
    array = np.asarray(pil_image)

    # Если изображение серое, оставляем два измерения
    if array.ndim == 2:
        return np.array(array, dtype=np.uint8, copy=True)

    return np.ascontiguousarray(
        array,
        dtype=np.uint8
    )


def change_brightness(image, value):
    # Прибавляем (вычитаем) значение
    result = image.astype(np.int16) + int(value)

    # Ограничиваем яркость диапазоном 0–255
    result = np.clip(result, 0, 255)

    return result.astype(np.uint8)


def change_contrast(image, factor):
    """
    Изменение контрастности относительно уровня 128
    """
    result = image.astype(np.float32)

    result = (result - 128.0) * float(factor) + 128.0

    result = np.clip(result, 0, 255)

    return result.astype(np.uint8)


def make_negative(image):
    return 255 - image


def manual_threshold(gray, threshold):

    # Создаём чёрное изображение
    result = np.zeros(gray.shape, dtype=np.uint8)

    result[gray > threshold] = 255

    return result


# метод оцу
def otsu_threshold(gray):

    # Превращаем двумерное изображение в одномерный массив
    pixels = gray.ravel()
    total = pixels.size

    # Создаём гистограмму из 256 уровней
    hist = np.zeros(256, dtype=np.int64)

    # Считаем количество пикселей каждого уровня яркости
    for pixel in pixels:
        hist[int(pixel)] += 1

    # Сумма всех яркостей
    total_sum = 0.0

    for level in range(256):
        total_sum += level * int(hist[level])

    # Начальные значения для первого класса
    weight_background = 0
    sum_background = 0.0

    # Максимальная найденная дисперсия
    best_variance = -1.0

    # Лучший порог
    best_threshold = 0

    # Перебираем возможные пороги
    for threshold in range(256):

        # Добавляем пиксели текущего уровня в первый класс
        weight_background += int(hist[threshold])

        sum_background += (
                threshold * int(hist[threshold])
        )

        # Количество пикселей второго класса
        weight_foreground = total - weight_background

        # Если один из классов пустой, пропускаем порог
        if weight_background == 0 or weight_foreground == 0:
            continue

        # Средняя яркость первого класса
        mean_background = (
                sum_background / weight_background
        )

        # Средняя яркость второго класса
        mean_foreground = (
                (total_sum - sum_background) / weight_foreground
        )

        # Разница между средними значениями классов
        difference = mean_background - mean_foreground

        # Межклассовая дисперсия
        variance = (
                weight_background *
                weight_foreground *
                difference ** 2
        )

        # Проверяем, является ли дисперсия максимальной
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold

    return best_threshold
def gaussian_kernel(size, sigma=None):
    # Размер ядра должен быть нечётным, чтобы был центральный элемент
    if size % 2 == 0:
        size += 1

    # Если сигма не задана, рассчитываем её автоматически
    # Сигма определяет ширину распределения весов:
    # чем она больше, тем сильнее учитываются удалённые элементы
    if sigma is None:
        sigma = max(1.0, size / 6.0)

    # Вычисляем радиус ядра — количество элементов от центра до края
    radius = size // 2

    # Создаём массив координат относительно центра ядра
    coordinates = np.arange(
        -radius,
        radius + 1,
        dtype=np.float32
    )
    # Рассчитываем вес каждой координаты по формуле Гаусса
    # Центральный элемент получает наибольший вес,
    # а чем дальше от центра, тем меньше вес
    kernel = np.exp(
        -(coordinates ** 2) / (2.0 * sigma ** 2)
    )
    # Нормализуем веса: делим каждый вес на сумму всех весов
    # Благодаря этому сумма всех коэффициентов будет равна 1
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


# Гауссово размытие
def gaussian_blur_manual(gray, block_size):

    kernel = gaussian_kernel(block_size)

    radius = block_size // 2
    source = gray.astype(np.float32)

    height, width = source.shape

    # Добавляем граничные пиксели слева и справа
    padded_x = np.pad(
        source,
        ((0, 0), (radius, radius)),
        mode="edge"
    )

    # Создаём массив для горизонтального результата
    horizontal = np.zeros_like(source)

    # Выполняем горизонтальную свёртку
    for index, weight in enumerate(kernel):
        horizontal += (
                weight *
                padded_x[:, index:index + width]
        )

    # Добавляем граничные строки сверху и снизу+
    padded_y = np.pad(
        horizontal,
        ((radius, radius), (0, 0)),
        mode="edge"
    )

    # Создаём массив результата
    result = np.zeros_like(source)

    # Выполняем вертикальную свёртку
    for index, weight in enumerate(kernel):
        result += (
                weight *
                padded_y[index:index + height, :]
        )

    return result


def adaptive_threshold(gray, block_size=35, constant=5):
    # Получаем минимальную сторону изображения
    min_side = min(gray.shape[:2])

    # Окно не может быть больше изображения
    block_size = min(block_size, min_side)

    # Размер окна должен быть нечётным
    if block_size % 2 == 0:
        block_size -= 1

    # Для слишком маленьких изображений используем обычный порог
    if block_size < 3:
        return manual_threshold(
            gray,
            int(np.mean(gray))
        )

    # Рассчитываем локальную яркость гауссовым размытием
    local_mean = gaussian_blur_manual(
        gray,
        block_size
    )

    # Рассчитываем локальный порог
    local_threshold = local_mean - constant

    # Создаём чёрный результат
    result = np.zeros(gray.shape, dtype=np.uint8)

    # Сравниваем яркость каждого пикселя с его локальным порогом
    result[
        gray.astype(np.float32) > local_threshold
        ] = 255

    return result

#выбор метода биноризации
def binarize(image, method, threshold):
    """Вызывает необходимый алгоритм бинаризации"""

    gray = to_gray(image)

    if method == "Метод Оцу":
        # Самостоятельно вычисляем оптимальный порог
        value = otsu_threshold(gray)

        # Применяем найденный порог
        result = manual_threshold(gray, value)

        return result, value

    if method == "Адаптивный":
        result = adaptive_threshold(
            gray,
            block_size=35,
            constant=5
        )

        return result, None

    # Обычная бинаризация с ручным порогом
    result = manual_threshold(gray, int(threshold))

    return result, int(threshold)


def stretch_channel(channel):
    """
    Линейное растяжение диапазона яркости
 (f - f_min) * 255 / (f_max - f_min)

    f_min — минимальная яркость
    f_max — максимальная яркость
    """

    minimum = int(channel.min())
    maximum = int(channel.max())

    # Если все пиксели одинаковые, преобразование не нужно
    if maximum == minimum:
        return channel.copy()

    source = channel.astype(np.float32)

    # Выполняем линейное растяжение
    result = (
            (source - minimum) *
            255.0 /
            (maximum - minimum)
    )

    return np.clip(
        np.round(result),
        0,
        255
    ).astype(np.uint8)


def rgb_to_ycrcb(image):
    """
    Y  — яркость
    Cr — цветоразностная составляющая красного
    Cb — цветоразностная составляющая синего
    """
    red = image[:, :, 0].astype(np.float32)
    green = image[:, :, 1].astype(np.float32)
    blue = image[:, :, 2].astype(np.float32)

    y = (
            0.299 * red +
            0.587 * green +
            0.114 * blue
    )

    # Вычисляем цветоразностные компоненты
    cr = (red - y) * 0.713 + 128.0
    cb = (blue - y) * 0.564 + 128.0

    # Объединяем каналы в один массив
    result = np.stack(
        (y, cr, cb),
        axis=2
    )

    return np.clip(
        np.round(result),
        0,
        255
    ).astype(np.uint8)


def ycrcb_to_rgb(image):
    """обратное преобразование YCrCb в RGB"""

    y = image[:, :, 0].astype(np.float32)

    cr = image[:, :, 1].astype(np.float32) - 128.0
    cb = image[:, :, 2].astype(np.float32) - 128.0

    red = y + 1.403 * cr
    blue = y + 1.773 * cb
    green = (
            y -
            0.714 * cr -
            0.344 * cb
    )

    # Объединяем каналы RGB
    result = np.stack(
        (red, green, blue),
        axis=2
    )

    return np.clip(
        np.round(result),
        0,
        255
    ).astype(np.uint8)


def stretch_histogram(image):
    """
    Растяжение диапазона яркости

    Для серого изображения обрабатывается весь массив
    Для цветного изображения обрабатывается только канал Y
    """

    if image.ndim == 2:
        return stretch_channel(image)

    # Переводим изображение в YCrCb
    ycrcb = rgb_to_ycrcb(image)

    # Извлекаем канал яркости
    y = ycrcb[:, :, 0]

    # Растягиваем его диапазон
    ycrcb[:, :, 0] = stretch_channel(y)

    # Возвращаемся в RGB
    return ycrcb_to_rgb(ycrcb)


def equalize_channel(channel):
    """
    эквализация гистограммы

    """

    # Получаем одномерный массив пикселей
    pixels = channel.ravel()

    # Создаём гистограмму на 256 уровней
    hist = np.zeros(256, dtype=np.int64)

    # Подсчитываем количество пикселей каждого уровня
    for pixel in pixels:
        hist[int(pixel)] += 1

    # Создаём накопленную гистограмму
    cdf = np.zeros(256, dtype=np.int64)

    running_sum = 0

    # Накапливаем количество пикселей
    for level in range(256):
        running_sum += int(hist[level])

        cdf[level] = running_sum

    # Ищем первый уровень, который встречается в изображении
    nonzero_levels = np.flatnonzero(hist)

    if nonzero_levels.size == 0:
        return channel.copy()

    # Первое ненулевое значение CDF (накопленное кол-во пикселей)
    cdf_min = int(cdf[int(nonzero_levels[0])])

    # Общее количество пикселей
    total = pixels.size

    # Знаменатель формулы
    denominator = total - cdf_min

    if denominator <= 0:
        return channel.copy()

    # Создаём таблицу преобразования
    # Для каждого старого уровня яркости будет рассчитан новый
    lut = np.zeros(256, dtype=np.uint8)

    for level in range(256):
        value = (
                (int(cdf[level]) - cdf_min) *
                255.0 /
                denominator
        )

        # Ограничиваем значение диапазоном 0–255
        lut[level] = np.uint8(
            np.clip(round(value), 0, 255)
        )

    # Применяем таблицу ко всем пикселям
    return lut[channel]


def equalize_histogram(image):
    """
    Эквализация яркости
    Для цветного изображения изменяется только канал Y
    """

    if image.ndim == 2:
        return equalize_channel(image)

    # Переводим изображение в YCrCb
    ycrcb = rgb_to_ycrcb(image)

    # Выравниваем гистограмму яркости
    ycrcb[:, :, 0] = equalize_channel(
        ycrcb[:, :, 0]
    )

    # Преобразуем изображение обратно в RGB
    return ycrcb_to_rgb(ycrcb)


def image_statistics(image):
    # Получаем изображение яркости
    gray = to_gray(image)

    # Переводим пиксели в одномерный массив
    values = gray.astype(np.float64).ravel()

    # Количество пикселей
    count = values.size

    # Среднее арифметическое
    mean_value = np.sum(values) / count

    # Дисперсия
    variance = np.sum(
        (values - mean_value) ** 2
    ) / count

    # Среднеквадратическое отклонение
    std_value = math.sqrt(variance)

    # Минимальное и максимальное значения
    min_value = int(values.min())
    max_value = int(values.max())

    return (
        float(mean_value),
        float(std_value),
        min_value,
        max_value
    )


def histogram(image):
    """
    построение гистограммы яркости
    """
    gray = to_gray(image)
    counts = np.zeros(256, dtype=np.int64)

    for pixel in gray.ravel():
        counts[int(pixel)] += 1

    return counts


class PhotoLabApp:

    def __init__(self, root, initial_path=None):

        self.root = root

        self.root.title(
            "ЛР №5 — Коррекция фотоизображения"
        )

        self.root.geometry("1450x850")
        self.root.minsize(1120, 700)

        # Исходное изображение
        self.original = None

        # Рабочее изображение
        self.work = None

        # История изменений
        self.history = []

        # Выделенная область
        self.roi = None

        # Начальная точка выделения
        self.drag_start = None

        # Размер отображаемого изображения
        self.display_size = (1, 1)

        # Ссылки на изображения Tkinter
        self.tk_original = None
        self.tk_result = None

        self.last_saved = ""

        self._build_interface()

        if initial_path and os.path.isfile(initial_path):
            self.load_image(initial_path)
        else:
            self.root.after(150, self.open_image)

    # интерфейс
    def _build_interface(self):

        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        panel = ttk.Frame(
            self.root,
            width=PANEL_WIDTH,
            padding=8
        )

        panel.grid(
            row=0,
            column=0,
            sticky="ns"
        )

        panel.grid_propagate(False)

        ttk.Button(
            panel,
            text="Открыть изображение...",
            command=self.open_image
        ).pack(fill="x", pady=(0, 5))

       
        self._section(panel, "ТОНОВАЯ КОРРЕКЦИЯ")

        self.brightness_label = ttk.Label(
            panel,
            text="Яркость: 0"
        )
        self.brightness_label.pack(anchor="w")

        self.brightness_var = tk.IntVar(value=0)

        ttk.Scale(
            panel,
            from_=-100,
            to=100,
            variable=self.brightness_var,
            command=self._on_tone_slider
        ).pack(fill="x")

        ttk.Button(
            panel,
            text="Применить яркость",
            command=self.apply_brightness
        ).pack(fill="x", pady=(2, 7))

        self.contrast_label = ttk.Label(
            panel,
            text="Контрастность: 1.00"
        )
        self.contrast_label.pack(anchor="w")

        self.contrast_var = tk.DoubleVar(value=1.0)

        ttk.Scale(
            panel,
            from_=0.2,
            to=3.0,
            variable=self.contrast_var,
            command=self._on_tone_slider
        ).pack(fill="x")

        ttk.Button(
            panel,
            text="Применить контрастность",
            command=self.apply_contrast
        ).pack(fill="x", pady=(2, 5))

        self._section(panel, "ИЗМЕНЕНИЕ ЦВЕТНОСТИ")

        ttk.Button(
            panel,
            text="Оттенки серого",
            command=lambda: self.apply_operation(to_gray)
        ).pack(fill="x", pady=2)

        ttk.Button(
            panel,
            text="Негатив",
            command=lambda: self.apply_operation(make_negative)
        ).pack(fill="x", pady=2)

        self._section(panel, "ПОРОГОВАЯ ОБРАБОТКА")

        ttk.Label(
            panel,
            text="Метод выбора порога:"
        ).pack(anchor="w")

        self.method_var = tk.StringVar(value="Вручную")

        self.method_box = ttk.Combobox(
            panel,
            textvariable=self.method_var,
            values=["Вручную", "Метод Оцу", "Адаптивный"],
            state="readonly"
        )

        self.method_box.pack(fill="x", pady=2)

        self.threshold_label = ttk.Label(
            panel,
            text="Порог: 128"
        )
        self.threshold_label.pack(anchor="w")

        self.threshold_var = tk.IntVar(value=128)

        self.threshold_scale = ttk.Scale(
            panel,
            from_=0,
            to=255,
            variable=self.threshold_var,
            command=self._on_threshold_slider
        )

        self.threshold_scale.pack(fill="x")

        self.method_box.bind(
            "<<ComboboxSelected>>",
            self._on_method_change
        )

        ttk.Button(
            panel,
            text="Выполнить бинаризацию",
            command=self.apply_binarization
        ).pack(fill="x", pady=(3, 5))

        self._section(panel, "ПРЕОБРАЗОВАНИЕ ГИСТОГРАММЫ")

        ttk.Button(
            panel,
            text="Растянуть диапазон яркости",
            command=lambda: self.apply_operation(stretch_histogram)
        ).pack(fill="x", pady=2)

        ttk.Button(
            panel,
            text="Эквализация гистограммы",
            command=lambda: self.apply_operation(equalize_histogram)
        ).pack(fill="x", pady=2)

        self._section(panel, "ВЫДЕЛЕНИЕ И СЛУЖЕБНЫЕ")

        ttk.Label(
            panel,
            text="Выдели область мышью на правом изображении,\n"
                 "чтобы обрабатывать только её.",
            foreground="gray",
            wraplength=225
        ).pack(anchor="w", pady=(0, 3))

        ttk.Button(
            panel,
            text="Убрать выделение",
            command=self.clear_selection
        ).pack(fill="x", pady=2)

        ttk.Button(
            panel,
            text="Отменить последний шаг",
            command=self.undo
        ).pack(fill="x", pady=2)

        ttk.Button(
            panel,
            text="Вернуть оригинал",
            command=self.restore_original
        ).pack(fill="x", pady=2)

        ttk.Button(
            panel,
            text="Сохранить результат...",
            command=self.save_image
        ).pack(fill="x", pady=2)

        ttk.Label(
            panel,
            text="Клавиши: Ctrl+O — открыть, Ctrl+S — сохранить,\n"
                 "Ctrl+Z — отменить, R — оригинал",
            foreground="gray",
            wraplength=225
        ).pack(anchor="w", pady=(10, 0))

        # Правая часть окна.
        content = ttk.Frame(
            self.root,
            padding=(5, 8, 8, 5)
        )

        content.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        content.columnconfigure(0, weight=1, uniform="images")
        content.columnconfigure(1, weight=1, uniform="images")
        content.rowconfigure(1, weight=1)

        ttk.Label(
            content,
            text="ИСХОДНОЕ ИЗОБРАЖЕНИЕ",
            font=("Arial", 11, "bold")
        ).grid(row=0, column=0, pady=(0, 5))

        ttk.Label(
            content,
            text="РЕЗУЛЬТАТ ОБРАБОТКИ",
            font=("Arial", 11, "bold")
        ).grid(row=0, column=1, pady=(0, 5))

        self.original_view = tk.Label(
            content,
            text="Откройте изображение",
            bg="#eeeeee",
            relief="solid",
            bd=1,
            anchor="center"
        )

        self.original_view.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=4,
            pady=3
        )

        self.result_view = tk.Label(
            content,
            text="Здесь появится результат",
            bg="#eeeeee",
            relief="solid",
            bd=1,
            anchor="center",
            cursor="crosshair"
        )

        self.result_view.grid(
            row=1,
            column=1,
            sticky="nsew",
            padx=4,
            pady=3
        )

        self.result_view.bind(
            "<ButtonPress-1>",
            self._selection_start
        )

        self.result_view.bind(
            "<B1-Motion>",
            self._selection_drag
        )

        self.result_view.bind(
            "<ButtonRelease-1>",
            self._selection_end
        )

        self.original_stats = ttk.Label(
            content,
            text="Статистика исходного изображения"
        )

        self.original_stats.grid(
            row=2,
            column=0,
            pady=(5, 2)
        )

        self.result_stats = ttk.Label(
            content,
            text="Статистика результата"
        )

        self.result_stats.grid(
            row=2,
            column=1,
            pady=(5, 2)
        )

        self.original_hist = tk.Canvas(
            content,
            width=HIST_WIDTH,
            height=HIST_HEIGHT,
            bg="white",
            highlightthickness=1,
            highlightbackground="#cccccc"
        )

        self.original_hist.grid(
            row=3,
            column=0,
            sticky="ew",
            padx=4,
            pady=3
        )

        self.result_hist = tk.Canvas(
            content,
            width=HIST_WIDTH,
            height=HIST_HEIGHT,
            bg="white",
            highlightthickness=1,
            highlightbackground="#cccccc"
        )

        self.result_hist.grid(
            row=3,
            column=1,
            sticky="ew",
            padx=4,
            pady=3
        )

        ttk.Label(
            content,
            text="Гистограмма яркости исходного изображения (Y)"
        ).grid(row=4, column=0)

        ttk.Label(
            content,
            text="Гистограмма яркости результата (Y)"
        ).grid(row=4, column=1)

        self.status = ttk.Label(
            self.root,
            text="Откройте изображение для начала работы.",
            anchor="w",
            relief="sunken",
            padding=4
        )

        self.status.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew"
        )

        self.root.bind(
            "<Control-o>",
            lambda _e: self.open_image()
        )

        self.root.bind(
            "<Control-s>",
            lambda _e: self.save_image()
        )

        self.root.bind(
            "<Control-z>",
            lambda _e: self.undo()
        )

        self.root.bind(
            "<KeyPress-r>",
            lambda _e: self.restore_original()
        )

        self.root.bind(
            "<KeyPress-R>",
            lambda _e: self.restore_original()
        )

    def _section(self, parent, title):

        ttk.Label(
            parent,
            text=title,
            font=("Arial", 9, "bold")
        ).pack(anchor="w", pady=(9, 3))

    # загрузка изображения
    def open_image(self):

        path = filedialog.askopenfilename(
            title="Выберите фотоизображение",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("Все файлы", "*.*")
            ]
        )

        if path:
            self.load_image(path)

    def load_image(self, path):

        try:

            # Открываем изображение библиотекой Pillow
            with Image.open(path) as pil_image:

                # Преобразуем его в массив NumPy
                image = from_pil(pil_image)

        except Exception as error:

            messagebox.showerror(
                "Ошибка",
                f"Не удалось открыть файл:\n{path}\n\n{error}"
            )

            return

        if image is None or image.size == 0:
            messagebox.showerror(
                "Ошибка",
                "Не удалось прочитать изображение."
            )

            return

        # Проверяем структуру изображения
        if image.ndim not in (2, 3):
            messagebox.showerror(
                "Ошибка",
                "Неподдерживаемая структура изображения."
            )

            return

        # Для цветного изображения должно быть три канала
        if image.ndim == 3 and image.shape[2] != 3:
            messagebox.showerror(
                "Ошибка",
                "Неподдерживаемое количество каналов."
            )

            return

        # Приводим данные к формату uint8
        image = np.ascontiguousarray(
            image,
            dtype=np.uint8
        )

        # Сохраняем оригинал
        self.original = image.copy()

        # Создаём рабочую копию
        self.work = image.copy()

        self.history.clear()

        self.roi = None
        self.drag_start = None

        self._reset_sliders()

        self.last_saved = ""

        self.root.title(
            f"ЛР №5 — {os.path.basename(path)}"
        )

        self.refresh()

    def preview(self):

        result = self.work.copy()

        brightness = self.brightness_var.get()
        contrast = self.contrast_var.get()

        # Функция тоновой коррекции фрагмента
        def process(fragment):
            changed = change_brightness(
                fragment,
                brightness
            )

            changed = change_contrast(
                changed,
                contrast
            )

            return changed

        # Если выделения нет, обрабатываем всё изображение
        if self.roi is None:
            return process(result)

        # Координаты выделенной области
        x1, y1, x2, y2 = self.roi

        # Обрабатываем только выделенный фрагмент
        result[y1:y2, x1:x2] = process(
            result[y1:y2, x1:x2]
        )

        return result

    def _fit_image(self, image, max_width, max_height):

        height, width = image.shape[:2]

        # Коэффициент уменьшения
        scale = min(
            max_width / width,
            max_height / height,
            1.0
        )

        new_width = max(
            1,
            int(round(width * scale))
        )

        new_height = max(
            1,
            int(round(height * scale))
        )

        if (new_width, new_height) == (width, height):
            return image.copy()

        # Изменение размера выполняется Pillow
        pil_image = to_pil(image)

        resized = pil_image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        return from_pil(resized)

    def refresh(self):

        if self.original is None:
            return

        current = self.preview()

        # Отображаем оригинал
        left_display = self._fit_image(
            self.original,
            IMAGE_MAX_WIDTH,
            IMAGE_MAX_HEIGHT
        )

        left_pil = to_pil(left_display)

        self.tk_original = ImageTk.PhotoImage(left_pil)

        self.original_view.configure(
            image=self.tk_original,
            text=""
        )

        # Отображаем результат
        right_display = self._fit_image(
            current,
            IMAGE_MAX_WIDTH,
            IMAGE_MAX_HEIGHT
        )

        self.display_size = (
            right_display.shape[1],
            right_display.shape[0]
        )

        right_pil = to_pil(right_display)

        # Рисуем рамку выделения
        if self.roi is not None:
            x1, y1, x2, y2 = self.roi

            original_h, original_w = current.shape[:2]

            sx = right_display.shape[1] / original_w
            sy = right_display.shape[0] / original_h

            draw = ImageDraw.Draw(right_pil)

            draw.rectangle(
                (
                    int(x1 * sx),
                    int(y1 * sy),
                    int(x2 * sx),
                    int(y2 * sy)
                ),
                outline=(255, 0, 0),
                width=1
            )

        self.tk_result = ImageTk.PhotoImage(right_pil)

        self.result_view.configure(
            image=self.tk_result,
            text=""
        )

        # При выделении обе статистики и гистограммы считаются по одной области
        if self.roi is not None:
            x1, y1, x2, y2 = self.roi
            original_for_stats = self.original[y1:y2, x1:x2]
            result_for_stats = current[y1:y2, x1:x2]

            if original_for_stats.size == 0 or result_for_stats.size == 0:
                original_for_stats = self.original
                result_for_stats = current
        else:
            original_for_stats = self.original
            result_for_stats = current

        left_mean, left_std, left_min, left_max = (
            image_statistics(original_for_stats)
        )

        self.original_stats.configure(
            text=f"Средняя яркость: {left_mean:.2f}   "
                 f"СКО: {left_std:.2f}   "
                 f"min/max: {left_min}/{left_max}"
        )

        right_mean, right_std, right_min, right_max = (
            image_statistics(result_for_stats)
        )

        self.result_stats.configure(
            text=f"Средняя яркость: {right_mean:.2f}   "
                 f"СКО: {right_std:.2f}   "
                 f"min/max: {right_min}/{right_max}"
        )

        left_hist = histogram(original_for_stats)
        right_hist = histogram(result_for_stats)

        # Отображаем гистограммы
        self._draw_histogram(
            self.original_hist,
            left_hist
        )

        self._draw_histogram(
            self.result_hist,
            right_hist
        )

        # Обновляем строку состояния
        height, width = self.work.shape[:2]

        if self.roi:

            x1, y1, x2, y2 = self.roi

            area = (x2 - x1) * (y2 - y1)

            selection_text = (
                f"Выделенная область: {area} пикс."
            )

        else:

            selection_text = "Выделение отсутствует"

        self.status.configure(
            text=f"Размер: {width} × {height} px | "
                 f"{selection_text} | "
                 f"Ctrl+Z — отмена | Ctrl+S — сохранить"
                 + (
                     f" | {self.last_saved}"
                     if self.last_saved else ""
                 )
        )

    def _draw_histogram(self, canvas, counts):

        canvas.delete("all")

        width = int(canvas.winfo_width())

        height = HIST_HEIGHT

        if width < 100:
            width = HIST_WIDTH

        left_margin = 8
        right_margin = 8
        top_margin = 8
        bottom_margin = 22

        graph_width = (
                width - left_margin - right_margin
        )

        graph_height = (
                height - top_margin - bottom_margin
        )

        max_count = max(
            1,
            int(counts.max())
        )

        # Начальная точка многоугольника
        points = [
            (left_margin, height - bottom_margin)
        ]

        # Вычисляем координаты всех 256 уровней
        for level in range(256):
            x = (
                    left_margin +
                    level / 255 * graph_width
            )

            y = (
                    height - bottom_margin -
                    (counts[level] / max_count) * graph_height
            )

            points.append((x, y))

        points.append(
            (width - right_margin, height - bottom_margin)
        )

        # Рисуем многоугольник гистограммы
        canvas.create_polygon(
            points,
            fill="#397e70",
            outline="#245b50"
        )

        # Подписи оси яркости
        for level in (0, 64, 128, 192, 255):
            x = (
                    left_margin +
                    level / 255 * graph_width
            )

            canvas.create_line(
                x,
                height - bottom_margin,
                x,
                height - bottom_margin + 4,
                fill="black"
            )

            canvas.create_text(
                x,
                height - 8,
                text=str(level),
                font=("Arial", 8),
                anchor="center"
            )

    # обработка ползунков
    def _on_tone_slider(self, _value=None):

        self.brightness_label.configure(
            text=f"Яркость: {self.brightness_var.get():+d}"
        )

        self.contrast_label.configure(
            text=f"Контрастность: {self.contrast_var.get():.2f}"
        )

        self.refresh()

    def _on_threshold_slider(self, _value=None):

        self.threshold_label.configure(
            text=f"Порог: {self.threshold_var.get():.0f}"
        )

    def _on_method_change(self, _event=None):

        manual = (
                self.method_var.get() == "Вручную"
        )

        self.threshold_scale.configure(
            state="normal" if manual else "disabled"
        )

        self.threshold_label.configure(
            foreground="black" if manual else "gray"
        )

    def _reset_sliders(self):

        self.brightness_var.set(0)
        self.contrast_var.set(1.0)
        self.threshold_var.set(128)

        self.brightness_label.configure(
            text="Яркость: 0"
        )

        self.contrast_label.configure(
            text="Контрастность: 1.00"
        )

        self.threshold_label.configure(
            text="Порог: 128"
        )

        self.method_var.set("Вручную")

        self._on_method_change()

    # применение операций
    def _apply_to_selection(self, image, operation):

        if self.roi is None:
            return operation(image)

        x1, y1, x2, y2 = self.roi
        height, width = image.shape[:2]

        # Ограничиваем выделение границами изображения
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            return image.copy()

        result = image.copy()
        fragment = image[y1:y2, x1:x2].copy()
        processed = operation(fragment)

        # Меняем формат только у обработанного фрагмента
        if processed.ndim == 2 and result.ndim == 3:
            processed = np.stack((processed, processed, processed), axis=2)

        elif processed.ndim == 3 and result.ndim == 2:
            processed = to_gray(processed)

        if processed.shape[:2] != (y2 - y1, x2 - x1):
            raise ValueError("Операция изменила размер выделенной области.")

        result[y1:y2, x1:x2] = processed

        return result

    def _commit(self, new_image):

        if new_image is None:
            return

        # Сохраняем предыдущее состояние
        self.history.append(
            self.work.copy()
        )

        # Ограничиваем историю 30 операциями
        if len(self.history) > 30:
            self.history.pop(0)

        # Записываем новый результат
        self.work = new_image.copy()

        self._reset_sliders()

        self.refresh()

    def apply_brightness(self):

        if self.work is None:
            return

        if self.brightness_var.get() == 0:
            return

        self._commit(
            self.preview()
        )

    def apply_contrast(self):

        if self.work is None:
            return

        if abs(self.contrast_var.get() - 1.0) < 0.001:
            return

        self._commit(
            self.preview()
        )

    def apply_operation(self, operation):

        if self.work is None:
            return

        current = self.preview()

        result = self._apply_to_selection(
            current,
            operation
        )

        self._commit(result)

    def apply_binarization(self):

        if self.work is None:
            return

        method = self.method_var.get()

        threshold = int(
            round(self.threshold_var.get())
        )

        # Выбираем необходимую функцию
        operation = lambda img: binarize(
            img,
            method,
            threshold
        )[0]

        current = self.preview()

        result = self._apply_to_selection(
            current,
            operation
        )

        self._commit(result)

    # выделение области
    def _selection_start(self, event):

        if self.work is None:
            return

        self.drag_start = (event.x, event.y)

    def _widget_to_original(self, x, y):
        """Перевод координат мыши в координаты исходного изображения"""

        display_w, display_h = self.display_size
        original_h, original_w = self.work.shape[:2]

        widget_w = max(1, self.result_view.winfo_width())
        widget_h = max(1, self.result_view.winfo_height())

        # Учитываем свободное место вокруг изображения в виджете
        offset_x = max(0, (widget_w - display_w) // 2)
        offset_y = max(0, (widget_h - display_h) // 2)

        image_x = min(max(0, x - offset_x), display_w)
        image_y = min(max(0, y - offset_y), display_h)

        original_x = int(image_x * original_w / display_w)
        original_y = int(image_y * original_h / display_h)

        return (
            min(max(original_x, 0), original_w),
            min(max(original_y, 0), original_h)
        )

    def _selection_drag(self, event):

        if self.drag_start is None or self.work is None:
            return

        x0, y0 = self._widget_to_original(
            *self.drag_start
        )

        x1, y1 = self._widget_to_original(
            event.x,
            event.y
        )

        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))

        if right > left and bottom > top:
            self.roi = (
                left,
                top,
                right,
                bottom
            )

            self.refresh()

    def _selection_end(self, event):

        if self.drag_start is None:
            return

        self._selection_drag(event)

        self.drag_start = None

        if self.roi:

            x1, y1, x2, y2 = self.roi

            if x2 - x1 < 3 or y2 - y1 < 3:
                self.roi = None

        self.refresh()

    def clear_selection(self):

        self.roi = None
        self.drag_start = None

        self.refresh()

    # отмена и восстановление
    def undo(self):

        if self.work is None:
            return

        if not self.history:
            messagebox.showinfo(
                "Отмена",
                "Нет операций для отмены."
            )
            return

        self.work = self.history.pop()

        # Выделение остаётся на том же месте после отмены
        self._reset_sliders()
        self.refresh()

    def restore_original(self):

        if self.original is None:
            return

        self._commit(self.original.copy())

    def save_image(self):

        if self.work is None:
            messagebox.showwarning(
                "Сохранение",
                "Сначала откройте изображение."
            )

            return

        path = filedialog.asksaveasfilename(
            title="Сохранить обработанное изображение",
            defaultextension=".png",
            initialfile="result.png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg"),
                ("BMP", "*.bmp"),
                ("Все файлы", "*.*")
            ]
        )

        if not path:
            return

        # Получаем текущее изображение с учётом ползунков
        result = self.preview()

        extension = os.path.splitext(path)[1].lower()

        try:

            # Преобразуем массив RGB в изображение Pillow
            pil_result = to_pil(result)

            if extension in (".jpg", ".jpeg"):

                pil_result = pil_result.convert("RGB")

                pil_result.save(
                    path,
                    format="JPEG",
                    quality=95
                )

            elif extension == ".bmp":

                pil_result.save(
                    path,
                    format="BMP"
                )

            else:

                pil_result.save(
                    path,
                    format="PNG"
                )

        except Exception as error:

            messagebox.showerror(
                "Ошибка сохранения",
                str(error)
            )

            return

        self.last_saved = f"Сохранено: {path}"

        self.refresh()

        messagebox.showinfo(
            "Сохранение",
            f"Результат сохранён:\n{path}"
        )


def main():
    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else None
    )

    # Создаём главное окно Tkinter
    root = tk.Tk()

    # Создаём приложение
    PhotoLabApp(root, path)

    # Запускаем главный цикл обработки событий
    root.mainloop()


if __name__ == "__main__":
    main()
