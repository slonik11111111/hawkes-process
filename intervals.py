# ============================================================================
# КОНСТАНТЫ
# ============================================================================

MIN_EVENTS = 250  # Минимум событий для включения юзера
BETA = 0.995  # Коэффициент экспоненциального взвешивания
N_BOOTSTRAP = 500  # Количество bootstrap путей
TEST_DAYS = 20  # Количество дней для генерирования путей
GRADIENT_STEPS_TRAIN = 500  # Количество шагов градиентного спуска 
GRADIENT_STEPS_BOOTSTRAP = 100  # Количество шагов градиентного спуска
LEARNING_RATE_TRAIN = 0.01  # Скорость обучения
LEARNING_RATE_BOOTSTRAP = 0.05  # Скорость обучения
N_JOBS = -1  # -1 = все ядра, 1 = без параллелизма


# ============================================================================
# ЯЧЕЙКА 1: ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ============================================================================

import zipfile
import pandas as pd
import numpy as np
from tqdm import tqdm

# ============================================================================
# ЯЧЕЙКА 0: ИНИЦИАЛИЗАЦИЯ ЛОГИРОВАНИЯ
# ============================================================================

LOG_FILE = "validation_log.txt"
log_file = open(LOG_FILE, 'w', encoding='utf-8')

def log_print(msg=""):
    """Пишет одновременно в консоль и в файл"""
    print(msg)
    log_file.write(msg + '\n')
    log_file.flush()

log_print("Загружаю данные...")
with zipfile.ZipFile("dayuses.csv.zip", "r") as zip_ref:
    with zip_ref.open("dayuses.csv") as file:
        df = pd.read_csv(file)

df['event_date'] = pd.to_datetime(df['event_date'])
df = df[['event_date', 'user_id', 'searches']]

log_print(f"Загружено строк: {len(df)}")
log_print(f"Дата диапазон: {df['event_date'].min()} до {df['event_date'].max()}")


# ============================================================================
# ЯЧЕЙКА 2: ФИЛЬТРАЦИЯ ЮЗЕРОВ
# ============================================================================

total_users = df['user_id'].nunique()
log_print(f"\nВсего уникальных юзеров: {total_users}")

user_stats = df.groupby('user_id').size().reset_index(name='event_count')
active_users = user_stats[user_stats['event_count'] >= MIN_EVENTS]['user_id'].values

log_print(f"Юзеров с >= {MIN_EVENTS} событиями: {len(active_users)}")


# ============================================================================
# ЯЧЕЙКА 3: ФУНКЦИЯ ДЛЯ СОЗДАНИЯ ВРЕМЕННОГО РЯДА
# ============================================================================

def create_user_timeseries(user_df):
    """Преобразует данные юзера в временной ряд с заполненными пропусками нулями"""
    try:
        user_df = user_df.copy()
        user_df = user_df.dropna(subset=['event_date', 'searches'])
        
        if len(user_df) == 0:
            return np.array([])
        
        daily = user_df.groupby('event_date')['searches'].sum()
        date_range = pd.date_range(daily.index.min(), daily.index.max(), freq='D')
        daily_filled = daily.reindex(date_range, fill_value=0)
        
        return daily_filled.values.astype(int)
    except:
        return np.array([])


# ============================================================================
# ЯЧЕЙКА 4: СОЗДАНИЕ TIMESERIES ДЛЯ ВСЕХ ЮЗЕРОВ
# ============================================================================

log_print("\nСоздаю временные ряды...")

timeseries_data = {}

for user_id in tqdm(active_users, desc="Обработка юзеров"):
    user_data = df[df['user_id'] == user_id]
    ts = create_user_timeseries(user_data)
    
    if len(ts) > 0:
        timeseries_data[user_id] = {
            'timeseries': ts,
            'length': len(ts),
            'mean': np.mean(ts),
            'std': np.std(ts)
        }

log_print(f"Успешно создано: {len(timeseries_data)} временных рядов")


# ============================================================================
# ЯЧЕЙКА 5: ONLINE LEARNING С ГРАДИЕНТНЫМ СПУСКОМ
# ============================================================================

def fit_poisson_hawkes_online(timeseries, mu_init=None, alpha_init=None):
    """
    Фитит модель λ(t+1) = μ + α * n_t используя scipy.optimize.minimize
    
    Parameters:
    - timeseries: numpy array временного ряда
    - mu_init, alpha_init: начальные значения (опционально)
    
    Returns: dict с параметрами
    """
    
    window_size = max(int(1 / (1 - BETA)), 5)
    
    if len(timeseries) < window_size:
        window = timeseries
    else:
        window = timeseries[-window_size:]
    
    n = len(window)
    
    # Инициализация
    mu = max(np.mean(window), 0.1) if mu_init is None else mu_init
    alpha = 0.0 if alpha_init is None else alpha_init
    
    if n < 2:
        return {'mu': mu, 'alpha': alpha, 'window_size': window_size}
    
    # Определяем objective function (логарифмическое правдоподобие Пуассона)
    def objective(params):
        mu_param, alpha_param = params
        loss = 0.0
        
        for t in range(n):
            if t == 0:
                lambda_t = mu_param
            else:
                lambda_t = mu_param + alpha_param * window[t - 1]
            
            lambda_t = max(lambda_t, 1e-6)
            
            # Отрицательное логарифмическое правдоподобие (минимизируем!)
            loss -= window[t] * np.log(lambda_t) - lambda_t
        
        return loss
    
    # Запускаем minimize
    from scipy.optimize import minimize
    
    result = minimize(
        fun=objective,
        x0=[mu, alpha],
        method='L-BFGS-B',
        bounds=[(0.01, 1000), (-0.99, 0.99)],
    )
    
    return {
        'mu': result.x[0],
        'alpha': result.x[1],
        'window_size': window_size
    }


def compute_timeseries_stats(timeseries):
    """
    Получает на вход временной ряд (numpy array)
    Возвращает словарь со статистиками
    """
    ts = timeseries.astype(float)
    
    # Считаем автокорреляцию lag-1
    if len(ts) < 2:
        autocorr_lag1 = np.nan
    else:
        mean_ts = ts.mean()
        c0 = np.mean((ts - mean_ts) ** 2)  # variance
        c1 = np.mean((ts[:-1] - mean_ts) * (ts[1:] - mean_ts))  # covariance lag-1
        if c0 < 1e-10:
            autocorr_lag1 = np.nan
        else:
            autocorr_lag1 = c1 / c0
    
    stats = {
        'mean': np.mean(ts),
        'std': np.std(ts),
        'min': np.min(ts),
        'max': np.max(ts),
        'median': np.median(ts),
        'autocorr_lag1': autocorr_lag1,
        'p_nonzero': np.mean(ts > 0)
    }
    
    return stats

# ============================================================================
# ЯЧЕЙКА 5B: ИМПОРТ ДЛЯ ПАРАЛЛЕЛИЗМА
# ============================================================================

try:
    from joblib import Parallel, delayed
    PARALLEL_AVAILABLE = True
    log_print(f"\n✓ joblib доступна (параллельное выполнение)")
except ImportError:
    log_print(f"\n⚠ joblib не установлена (будет последовательное выполнение)")
    PARALLEL_AVAILABLE = False


# ============================================================================
# ЯЧЕЙКА 6: BOOTSTRAP С ПРАВИЛЬНЫМ ФИТИРОВАНИЕМ
# ============================================================================

def bootstrap_with_online_fit(user_id, timeseries_train):
    """
    Генерирует bootstrap пути и фитирует с online learning
    
    На вход получает ТОЛЬКО тренировочную часть (без test дней)
    
    ВОЗВРАЩАЕТ:
    - user_id
    - final_mu: финальный параметр mu
    - final_alpha: финальный параметр alpha
    - bootstrap_stats_list: список из N_BOOTSTRAP словарей статистик
    - bootstrap_params: матрица (N_BOOTSTRAP, 2) с параметрами после каждой генерации
    
    Returns: (user_id, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params)
    """

    mu_init = None 
    alpha_init = None 
    window_len = max(int(1 / (1 - BETA)), 5)
    
    # Online learning на тренировочной части
    for i in range(0, len(timeseries_train) - window_len):
        current_window = timeseries_train[i : i + window_len]
        current_model = fit_poisson_hawkes_online(
            timeseries=current_window,
            mu_init=mu_init, 
            alpha_init=alpha_init)
        mu_init = current_model['mu']
        alpha_init = current_model['alpha']
    
    # Сохраняем финальные параметры
    final_mu = mu_init
    final_alpha = alpha_init
    
    # Bootstrap генерирование
    bootstrap_params = np.zeros((N_BOOTSTRAP, 2))
    bootstrap_stats_list = []
    
    for b in range(N_BOOTSTRAP):
        new_mu = mu_init
        new_alpha = alpha_init
        n_last = timeseries_train[-1]
        
        n_prev = n_last
        combined = timeseries_train.copy()
        
        # Генерируем TEST_DAYS новых дней
        for t in range(TEST_DAYS):
            lambda_t = new_mu + new_alpha * n_prev
            lambda_t = max(lambda_t, 1e-6)
            lambda_t = min(lambda_t, 1e7)

            n_curr = np.random.poisson(lambda_t)
            combined = np.append(combined, [n_curr])
            n_prev = n_curr
            new_params = fit_poisson_hawkes_online(
                timeseries=combined,
                mu_init=new_mu, 
                alpha_init=new_alpha)
            
            new_mu = new_params['mu']
            new_alpha = new_params['alpha']
        
        # Берём последние TEST_DAYS дней (генерированный блок)
        generated_block = combined[-TEST_DAYS:]
        
        # Считаем статистики для этого блока
        block_stats = compute_timeseries_stats(generated_block)
        
        # Сохраняем в список
        bootstrap_stats_list.append(block_stats)
        
        # Сохраняем финальные параметры
        bootstrap_params[b, 0] = new_mu
        bootstrap_params[b, 1] = new_alpha
    
    return (user_id, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params)

# ============================================================================
# ЯЧЕЙКА 7: ОСНОВНОЙ ЦИКЛ - ФИТИРОВАНИЕ И BOOTSTRAP
# ============================================================================

log_print(f"\nПодготавливаю данные для bootstrap...")

tasks = []
for user_id in timeseries_data.keys():
    ts = timeseries_data[user_id]['timeseries']
    if len(ts) > TEST_DAYS:
        # Передаём только тренировочную часть
        ts_train = ts[:-TEST_DAYS]
        tasks.append((user_id, ts_train))

log_print(f"Юзеров для обработки: {len(tasks)}")
log_print(f"Параметры: beta={BETA}")
log_print(f"  Train: gradient_steps={GRADIENT_STEPS_TRAIN}, learning_rate={LEARNING_RATE_TRAIN}")
log_print(f"  Bootstrap: gradient_steps={GRADIENT_STEPS_BOOTSTRAP}, learning_rate={LEARNING_RATE_BOOTSTRAP}\n")

# Параллельное выполнение bootstrap
if PARALLEL_AVAILABLE and N_JOBS != 1:
    log_print(f"Запускаю параллельно ({N_JOBS} ядер)...\n")
    results_list = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(bootstrap_with_online_fit)(user_id, ts_train)
        for user_id, ts_train in tasks
    )
else:
    log_print(f"Запускаю последовательно (параллелизм отключен)...\n")
    results_list = []
    for user_id, ts_train in tqdm(tasks, desc="Bootstrap"):
        result = bootstrap_with_online_fit(user_id, ts_train)
        results_list.append(result)


# ============================================================================
# ЯЧЕЙКА 8: ОБРАБОТКА BOOTSTRAP РЕЗУЛЬТАТОВ ДЛЯ ALPHA
# ============================================================================

log_print("\nОбработка результатов bootstrap для alpha...")

interval_stats = {}

for user_id, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params in tqdm(results_list, desc="Интервалы alpha"):
    # Собираем alpha_after из всех bootstrap генераций
    alpha_after_values = bootstrap_params[:, 1]
    
    ci_low = np.percentile(alpha_after_values, 2.5)
    ci_high = np.percentile(alpha_after_values, 97.5)
    ci_mid = (ci_low + ci_high) / 2
    ci_width = ci_high - ci_low
    
    # Позиция интервала относительно нуля
    if ci_low <= 0 <= ci_high:
        position = "covers_zero"
    elif ci_high < 0:
        position = "left_of_zero"
    else:
        position = "right_of_zero"
    
    interval_stats[user_id] = {
        'ci_low': ci_low,
        'ci_high': ci_high,
        'ci_mid': ci_mid,
        'ci_width': ci_width,
        'position': position
    }

# ============================================================================
# ЯЧЕЙКА 10: СТАТИСТИКА ПО ИНТЕРВАЛАМ (ГЛАВНЫЙ РЕЗУЛЬТАТ)
# ============================================================================

log_print("\n" + "="*70)
log_print("СТАТИСТИКА ДОВЕРИТЕЛЬНЫХ ИНТЕРВАЛОВ")
log_print("="*70)

covers_zero = sum(1 for s in interval_stats.values() if s['position'] == 'covers_zero')
left_of_zero = sum(1 for s in interval_stats.values() if s['position'] == 'left_of_zero')
right_of_zero = sum(1 for s in interval_stats.values() if s['position'] == 'right_of_zero')

total = len(interval_stats)

log_print(f"\nИтого юзеров: {total}")
log_print(f"\n Позиция 95% интервала для α:")
log_print(f"  ✓ Интервал содержит 0: {covers_zero} ({100*covers_zero/total:.1f}%)")
log_print(f"  ← Интервал слева от 0 (α < 0): {left_of_zero} ({100*left_of_zero/total:.1f}%)")
log_print(f"  → Интервал справа от 0 (α > 0): {right_of_zero} ({100*right_of_zero/total:.1f}%)")


# ============================================================================
# ЯЧЕЙКА 11A: ПРОВЕРКА РОБАСТНОСТИ - ЮЗЕРЫ С α < 0 (LEFT_OF_ZERO)
# ============================================================================

log_print("\n" + "="*70)
log_print("ПРОВЕРКА РОБАСТНОСТИ: ЮЗЕРЫ С α < 0")
log_print("="*70)

# Юзеры, для которых alpha значимо ОТРИЦАТЕЛЬНЫЙ
left_users = [
    user_id for user_id, stats in interval_stats.items() 
    if stats['position'] == 'left_of_zero'
]

log_print(f"\nНайдено юзеров с α < 0: {len(left_users)}")

if len(left_users) > 0:
    log_print(f"Переобучаю {len(left_users)} юзеров (α < 0)...\n")
    
    # Переобучаем
    refit_tasks_left = [
        (user_id, timeseries_data[user_id]['timeseries'][:-TEST_DAYS]) 
        for user_id in left_users
    ]
    
    if PARALLEL_AVAILABLE and N_JOBS != 1:
        refit_results_left = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(bootstrap_with_online_fit)(user_id, ts_train)
            for user_id, ts_train in refit_tasks_left
        )
    else:
        refit_results_left = []
        for user_id, ts_train in tqdm(refit_tasks_left, desc="Refit (α < 0)"):
            result = bootstrap_with_online_fit(user_id, ts_train)
            refit_results_left.append(result)
    
    # Вычислим новые интервалы для левых
    refit_stats_left = {}
    for user_id, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params in refit_results_left:
        alpha_after_values = bootstrap_params[:, 1]
        ci_low = np.percentile(alpha_after_values, 2.5)
        ci_high = np.percentile(alpha_after_values, 97.5)
        
        if ci_low <= 0 <= ci_high:
            position = "covers_zero"
        elif ci_high < 0:
            position = "left_of_zero"
        else:
            position = "right_of_zero"
        
        refit_stats_left[user_id] = {
            'ci_low': ci_low,
            'ci_high': ci_high,
            'ci_mid': (ci_low + ci_high) / 2,
            'ci_width': ci_high - ci_low,
            'position': position
        }
    
    log_print("\n" + "="*70)
    log_print("СТАТИСТИКА ДОВЕРИТЕЛЬНЫХ ИНТЕРВАЛОВ")
    log_print("="*70)

    covers_zero = sum(1 for s in refit_stats_left.values() if s['position'] == 'covers_zero')
    left_of_zero = sum(1 for s in refit_stats_left.values() if s['position'] == 'left_of_zero')
    right_of_zero = sum(1 for s in refit_stats_left.values() if s['position'] == 'right_of_zero')

    total = len(refit_stats_left)

    log_print(f"\nИтого юзеров: {total}")
    log_print(f"\n Позиция 95% интервала для α:")
    log_print(f"  ✓ Интервал содержит 0: {covers_zero} ({100*covers_zero/total:.1f}%)")
    log_print(f"  ← Интервал слева от 0 (α < 0): {left_of_zero} ({100*left_of_zero/total:.1f}%)")
    log_print(f"  → Интервал справа от 0 (α > 0): {right_of_zero} ({100*right_of_zero/total:.1f}%)")

# ============================================================================
# ЯЧЕЙКА 11B: ПРОВЕРКА РОБАСТНОСТИ - ЮЗЕРЫ С α > 0 (RIGHT_OF_ZERO)
# ============================================================================

log_print("\n\n" + "="*70)
log_print("ПРОВЕРКА РОБАСТНОСТИ: ЮЗЕРЫ С α > 0")
log_print("="*70)

# Юзеры, для которых alpha значимо ПОЛОЖИТЕЛЬНЫЙ
right_users = [
    user_id for user_id, stats in interval_stats.items() 
    if stats['position'] == 'right_of_zero'
]

log_print(f"\nНайдено юзеров с α > 0: {len(right_users)}")

if len(right_users) > 0:
    log_print(f"Переобучаю {len(right_users)} юзеров (α > 0)...\n")
    
    # Переобучаем
    refit_tasks_right = [
        (user_id, timeseries_data[user_id]['timeseries'][:-TEST_DAYS]) 
        for user_id in right_users
    ]
    
    if PARALLEL_AVAILABLE and N_JOBS != 1:
        refit_results_right = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(bootstrap_with_online_fit)(user_id, ts_train)
            for user_id, ts_train in refit_tasks_right
        )
    else:
        refit_results_right = []
        for user_id, ts_train in tqdm(refit_tasks_right, desc="Refit (α > 0)"):
            result = bootstrap_with_online_fit(user_id, ts_train)
            refit_results_right.append(result)
    
    # Вычислим новые интервалы для правых
    refit_stats_right = {}
    for user_id, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params in refit_results_right:
        alpha_after_values = bootstrap_params[:, 1]
        ci_low = np.percentile(alpha_after_values, 2.5)
        ci_high = np.percentile(alpha_after_values, 97.5)
        
        if ci_low <= 0 <= ci_high:
            position = "covers_zero"
        elif ci_high < 0:
            position = "left_of_zero"
        else:
            position = "right_of_zero"
        
        refit_stats_right[user_id] = {
            'ci_low': ci_low,
            'ci_high': ci_high,
            'ci_mid': (ci_low + ci_high) / 2,
            'ci_width': ci_high - ci_low,
            'position': position
        }
    
    log_print("\n" + "="*70)
    log_print("СТАТИСТИКА ДОВЕРИТЕЛЬНЫХ ИНТЕРВАЛОВ")
    log_print("="*70)

    covers_zero = sum(1 for s in refit_stats_right.values() if s['position'] == 'covers_zero')
    left_of_zero = sum(1 for s in refit_stats_right.values() if s['position'] == 'left_of_zero')
    right_of_zero = sum(1 for s in refit_stats_right.values() if s['position'] == 'right_of_zero')

    total = len(refit_stats_right)

    log_print(f"\nИтого юзеров: {total}")
    log_print(f"\n Позиция 95% интервала для α:")
    log_print(f"  ✓ Интервал содержит 0: {covers_zero} ({100*covers_zero/total:.1f}%)")
    log_print(f"  ← Интервал слева от 0 (α < 0): {left_of_zero} ({100*left_of_zero/total:.1f}%)")
    log_print(f"  → Интервал справа от 0 (α > 0): {right_of_zero} ({100*right_of_zero/total:.1f}%)")


# ============================================================================
# ЯЧЕЙКА 12: ВАЛИДАЦИЯ МОДЕЛИ (POSTERIOR PREDICTIVE CHECK)
# ============================================================================

log_print("\n" + "="*70)
log_print("ВАЛИДАЦИЯ МОДЕЛИ")
log_print("="*70)

def validate_single_user(user_id, timeseries_full, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params):
    """
    Валидирует модель для одного юзера
    
    Parameters:
    - user_id: идентификатор юзера
    - timeseries_full: полный временной ряд
    - final_mu, final_alpha: фиттированные параметры (из тренировочной части)
    - bootstrap_stats_list: список статистик из N_BOOTSTRAP генераций
    
    Returns: dict с результатами валидации или None
    """
    
    # Разделяем на train и test
    if len(timeseries_full) <= TEST_DAYS:
        return None
    
    test_ts = timeseries_full[-TEST_DAYS:]
    
    # Статистики на тестовой выборке
    test_stats = compute_timeseries_stats(test_ts)
    
    # Для каждой статистики считаем 95% интервал из bootstrap
    coverage_results = {}
    
    stat_names = ['mean', 'std', 'min', 'max', 'autocorr_lag1', 'p_nonzero']
    
    for stat_name in stat_names:
        # Собираем значения из bootstrap генераций
        bootstrap_values = np.array([stats[stat_name] for stats in bootstrap_stats_list])
        
        # 95% интервал
        q_low = np.percentile(bootstrap_values, 2.5)
        q_high = np.percentile(bootstrap_values, 97.5)
        
        # Реальное значение из теста
        real_value = test_stats[stat_name]
        is_covered = (q_low <= real_value <= q_high)
        
        coverage_results[stat_name] = is_covered
    
    new_alpha_values = bootstrap_params[:, 1]  # new_alpha из всех генераций
    q_low_alpha = np.percentile(new_alpha_values, 2.5)
    q_high_alpha = np.percentile(new_alpha_values, 97.5)
    
    # Реальная автокорреляция теста
    real_autocorr_test = test_stats['autocorr_lag1']
    
    # Попадает ли реальная autocorr в интервал new_alpha?
    is_covered_alpha = (q_low_alpha <= real_autocorr_test <= q_high_alpha)
    
    coverage_results['alpha'] = is_covered_alpha
    
    return coverage_results


# Подготавливаем данные для валидации
log_print("\nПодготавливаю данные для валидации...")

validation_tasks = []
for user_id, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params in results_list:
    if user_id in timeseries_data:
        ts_full = timeseries_data[user_id]['timeseries']
        if len(ts_full) > TEST_DAYS:
            validation_tasks.append((user_id, ts_full, final_mu, final_alpha, bootstrap_stats_list, bootstrap_params))

log_print(f"Юзеров для валидации: {len(validation_tasks)}")

# Функция-обертка для параллельной обработки
def validate_user_wrapper(user_id, ts_full, mu, alpha, stats_list, params):
    return validate_single_user(user_id, ts_full, mu, alpha, stats_list, params)

# Запускаем валидацию
log_print(f"\nЗапускаю валидацию...\n")

if PARALLEL_AVAILABLE and N_JOBS != 1:
    validation_results = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(validate_user_wrapper)(user_id, ts_full, mu, alpha, stats_list, params)
        for user_id, ts_full, mu, alpha, stats_list, params in validation_tasks
    )
else:
    validation_results = []
    for user_id, ts_full, mu, alpha, stats_list, params in tqdm(validation_tasks, desc="Валидация"):
        result = validate_single_user(user_id, ts_full, mu, alpha, stats_list, params)
        validation_results.append(result)

# Фильтруем None результаты
valid_results = [r for r in validation_results if r is not None]

# ============================================================================
# ЯЧЕЙКА 13: ВЫВОД РЕЗУЛЬТАТОВ ВАЛИДАЦИИ
# ============================================================================

log_print("\n" + "="*70)
log_print("РЕЗУЛЬТАТЫ")
log_print("="*70 + "\n")

stat_names_to_report = ['mean', 'std', 'min', 'max', 'autocorr_lag1', 'p_nonzero', 'alpha']

for stat_name in stat_names_to_report:
    covered = sum(1 for r in valid_results if r[stat_name])
    total = len(valid_results)
    coverage_pct = 100 * covered / total if total > 0 else 0
    log_print(f"{stat_name:<18} {coverage_pct:>6.1f}%")

log_print("\n" + "="*70)

log_file.close()
print(f"\n✓ Логи сохранены в {LOG_FILE}")