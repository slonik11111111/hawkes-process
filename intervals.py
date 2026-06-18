# ============================================================================
# КОНСТАНТЫ
# ============================================================================

MIN_EVENTS = 250  # Минимум событий для включения юзера
BETA = 0.95  # Коэффициент экспоненциального взвешивания
N_BOOTSTRAP = 100  # Количество bootstrap путей
TEST_DAYS = 20  # Количество дней для генерирования путей
GRADIENT_STEPS_TRAIN = 20  # Количество шагов градиентного спуска 
GRADIENT_STEPS_BOOTSTRAP = 5  # Количество шагов градиентного спуска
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

print("Загружаю данные...")
with zipfile.ZipFile("dayuses.csv.zip", "r") as zip_ref:
    with zip_ref.open("dayuses.csv") as file:
        df = pd.read_csv(file)

df['event_date'] = pd.to_datetime(df['event_date'])
df = df[['event_date', 'user_id', 'searches']]

print(f"Загружено строк: {len(df)}")
print(f"Дата диапазон: {df['event_date'].min()} до {df['event_date'].max()}")


# ============================================================================
# ЯЧЕЙКА 2: ФИЛЬТРАЦИЯ ЮЗЕРОВ
# ============================================================================

total_users = df['user_id'].nunique()
print(f"\nВсего уникальных юзеров: {total_users}")

user_stats = df.groupby('user_id').size().reset_index(name='event_count')
active_users = user_stats[user_stats['event_count'] >= MIN_EVENTS]['user_id'].values

print(f"Юзеров с >= {MIN_EVENTS} событиями: {len(active_users)}")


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

print("\nСоздаю временные ряды...")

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

print(f"Успешно создано: {len(timeseries_data)} временных рядов")


# ============================================================================
# ЯЧЕЙКА 5: ONLINE LEARNING С ГРАДИЕНТНЫМ СПУСКОМ
# ============================================================================

def fit_poisson_hawkes_online(timeseries, learning_rate, n_steps, mu_init = None, alpha_init = None):
    """
    Фитит модель λ(t+1) = μ + α * n_t используя градиентный спуск
    
    Берёт последние 1/(1-beta) дней и делает n_steps шагов спуска
    
    Параметры:
    - timeseries: numpy array временного ряда
    - beta: коэффициент взвешивания
    - learning_rate: скорость обучения
    - n_steps: количество шагов градиентного спуска
    
    Returns: dict с параметрами или None
    """
    
    # Эффективный размер окна
    window_size = max(int(1 / (1 - BETA)), 5)  # минимум 5 дней
    
    # Берём последние window_size дней
    if len(timeseries) < window_size:
        window = timeseries
    else:
        window = timeseries[-window_size:]
    
    n = len(window)
    
    # Инициализация параметров
    mu = max(np.mean(window), 0.1)
    alpha = 0.0

    if mu_init is not None:
        mu = mu_init
    if alpha_init is not None:
        alpha = alpha_init

    if n < 2:
        # Вернуть текущие инициализированные параметры вместо None
        return {
            'mu': mu,
            'alpha': alpha,
            'window_size': window_size
        }

    # Градиентный спуск
    for step in range(n_steps):
        # Вычисляем градиент
        grad_mu = 0.0
        grad_alpha = 0.0
        
        for t in range(n):
            grad_mu *= BETA
            grad_alpha *= BETA
            # Интенсивность в день t
            if t == 0:
                lambda_t = mu
            else:
                lambda_t = mu + alpha * window[t - 1]
            
            # Убедимся что положительная
            lambda_t = max(lambda_t, 1e-6)
            
            # Градиент логарифмического правдоподобия Пуассона
            # d/dμ (n*log(λ) - λ) = n/λ - 1
            # d/dα (n*log(λ) - λ) = n/λ * n_{t-1} - n_{t-1}
            
            grad_component = window[t] / lambda_t - 1
            grad_mu += grad_component
            
            if t > 0:
                grad_alpha += grad_component * window[t - 1]
        
        # Обновляем параметры (градиентный подъём, т.к. максимизируем)
        mu = mu + learning_rate * grad_mu / n
        alpha = alpha + learning_rate * grad_alpha / n
        
        # Убедимся что mu положительный
        mu = max(mu, 0.01)
        alpha = np.clip(alpha, -0.99, 0.99)
    
    return {
        'mu': mu,
        'alpha': alpha,
        'window_size': window_size
    }


# ============================================================================
# ЯЧЕЙКА 5B: ИМПОРТ ДЛЯ ПАРАЛЛЕЛИЗМА
# ============================================================================

try:
    from joblib import Parallel, delayed
    PARALLEL_AVAILABLE = True
    print(f"\n✓ joblib доступна (параллельное выполнение)")
except ImportError:
    print(f"\n⚠ joblib не установлена (будет последовательное выполнение)")
    PARALLEL_AVAILABLE = False


# ============================================================================
# ЯЧЕЙКА 6: BOOTSTRAP С ПРАВИЛЬНЫМ ФИТИРОВАНИЕМ
# ============================================================================

def bootstrap_with_online_fit(user_id, timeseries):
    """
    Генерирует bootstrap пути и фитирует с online learning
    
    Returns: (user_id, bootstrap_params) или (user_id, None)
    """

    mu_init = None 
    alpha_init = None 
    window_len = max(int(1 / (1 - BETA)), 5)
    for i in range(0, len(timeseries) - window_len):
        current_window = timeseries[i : i + window_len]
        current_model = fit_poisson_hawkes_online(
            timeseries=current_window,
            learning_rate=LEARNING_RATE_TRAIN, 
            n_steps = GRADIENT_STEPS_TRAIN, 
            mu_init=mu_init, 
            alpha_init=alpha_init)
        mu_init = current_model['mu']
        alpha_init = current_model['alpha']
    
    bootstrap_params = np.zeros((N_BOOTSTRAP, 2))
    
    for b in range(N_BOOTSTRAP):
        new_mu = mu_init
        new_alpha = alpha_init
        n_last = timeseries[-1]
        
        # Генерируем bootstrap путь (TEST_DAYS новых дней)
        # каждый раз при этом пересчитываем новые параметры 
        n_prev = n_last
        combined = timeseries.copy()
        for t in range(TEST_DAYS):
            lambda_t = new_mu + new_alpha * n_prev
            lambda_t = max(lambda_t, 1e-6)
            lambda_t = min(lambda_t, 1e7)

            n_curr = np.random.poisson(lambda_t)
            combined = np.append(combined, [n_curr])
            n_prev = n_curr
            new_params = fit_poisson_hawkes_online(
                timeseries=combined, 
                learning_rate=LEARNING_RATE_BOOTSTRAP,
                n_steps=GRADIENT_STEPS_BOOTSTRAP, 
                mu_init=new_mu, 
                alpha_init=new_alpha)
            
            new_mu = new_params['mu']
            new_alpha = new_params['alpha']
                
        bootstrap_params[b, 0] = new_mu
        bootstrap_params[b, 1] = new_alpha
    
    return (user_id, bootstrap_params)


# ============================================================================
# ЯЧЕЙКА 7: ОСНОВНОЙ ЦИКЛ - ФИТИРОВАНИЕ И BOOTSTRAP
# ============================================================================

print(f"\nПодготавливаю данные для bootstrap...")

tasks = []
for user_id in timeseries_data.keys():
    ts = timeseries_data[user_id]['timeseries']
    if len(ts) > TEST_DAYS:
        tasks.append((user_id, ts))

print(f"Юзеров для обработки: {len(tasks)}")
print(f"Параметры: beta={BETA}")
print(f"  Train: gradient_steps={GRADIENT_STEPS_TRAIN}, learning_rate={LEARNING_RATE_TRAIN}")
print(f"  Bootstrap: gradient_steps={GRADIENT_STEPS_BOOTSTRAP}, learning_rate={LEARNING_RATE_BOOTSTRAP}\n")

# Параллельное выполнение bootstrap
if PARALLEL_AVAILABLE and N_JOBS != 1:
    print(f"Запускаю параллельно ({N_JOBS} ядер)...\n")
    results_list = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(bootstrap_with_online_fit)(user_id, ts)
        for user_id, ts in tasks
    )
else:
    print(f"Запускаю последовательно (параллелизм отключен)...\n")
    results_list = []
    for user_id, ts in tqdm(tasks, desc="Bootstrap"):
        result = bootstrap_with_online_fit(user_id, ts)
        results_list.append(result)


# ============================================================================
# ЯЧЕЙКА 8: ВЫЧИСЛЕНИЕ 95% ИНТЕРВАЛОВ
# ============================================================================

print("\nВычисляю доверительные интервалы...")

interval_stats = {}

for user_id, result in tqdm(results_list):
    alpha_boot = result[:, 1]
    
    ci_low = np.percentile(alpha_boot, 2.5)
    ci_high = np.percentile(alpha_boot, 97.5)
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

print("\n" + "="*70)
print("СТАТИСТИКА ДОВЕРИТЕЛЬНЫХ ИНТЕРВАЛОВ")
print("="*70)

covers_zero = sum(1 for s in interval_stats.values() if s['position'] == 'covers_zero')
left_of_zero = sum(1 for s in interval_stats.values() if s['position'] == 'left_of_zero')
right_of_zero = sum(1 for s in interval_stats.values() if s['position'] == 'right_of_zero')

total = len(interval_stats)

print(f"\nИтого юзеров: {total}")
print(f"\n Позиция 95% интервала для α:")
print(f"  ✓ Интервал содержит 0: {covers_zero} ({100*covers_zero/total:.1f}%)")
print(f"  ← Интервал слева от 0 (α < 0): {left_of_zero} ({100*left_of_zero/total:.1f}%)")
print(f"  → Интервал справа от 0 (α > 0): {right_of_zero} ({100*right_of_zero/total:.1f}%)")


# ============================================================================
# ЯЧЕЙКА 11A: ПРОВЕРКА РОБАСТНОСТИ - ЮЗЕРЫ С α < 0 (LEFT_OF_ZERO)
# ============================================================================

print("\n" + "="*70)
print("ПРОВЕРКА РОБАСТНОСТИ: ЮЗЕРЫ С α < 0")
print("="*70)

# Юзеры, для которых alpha значимо ОТРИЦАТЕЛЬНЫЙ
left_users = [
    user_id for user_id, stats in interval_stats.items() 
    if stats['position'] == 'left_of_zero'
]

print(f"\nНайдено юзеров с α < 0: {len(left_users)}")

if len(left_users) > 0:
    print(f"Переобучаю {len(left_users)} юзеров (α < 0)...\n")
    
    # Переобучаем
    refit_tasks_left = [
        (user_id, timeseries_data[user_id]['timeseries']) 
        for user_id in left_users
    ]
    
    if PARALLEL_AVAILABLE and N_JOBS != 1:
        refit_results_left = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(bootstrap_with_online_fit)(user_id, ts)
            for user_id, ts in refit_tasks_left
        )
    else:
        refit_results_left = []
        for user_id, ts in tqdm(refit_tasks_left, desc="Refit (α < 0)"):
            result = bootstrap_with_online_fit(user_id, ts)
            refit_results_left.append(result)
    
    # Вычислим новые интервалы для левых
    refit_stats_left = {}
    for user_id, result in refit_results_left:
        alpha_boot = result[:, 1]
        ci_low = np.percentile(alpha_boot, 2.5)
        ci_high = np.percentile(alpha_boot, 97.5)
        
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
    
    print("\n" + "="*70)
    print("СТАТИСТИКА ДОВЕРИТЕЛЬНЫХ ИНТЕРВАЛОВ")
    print("="*70)

    covers_zero = sum(1 for s in refit_stats_left.values() if s['position'] == 'covers_zero')
    left_of_zero = sum(1 for s in refit_stats_left.values() if s['position'] == 'left_of_zero')
    right_of_zero = sum(1 for s in refit_stats_left.values() if s['position'] == 'right_of_zero')

    total = len(refit_stats_left)

    print(f"\nИтого юзеров: {total}")
    print(f"\n Позиция 95% интервала для α:")
    print(f"  ✓ Интервал содержит 0: {covers_zero} ({100*covers_zero/total:.1f}%)")
    print(f"  ← Интервал слева от 0 (α < 0): {left_of_zero} ({100*left_of_zero/total:.1f}%)")
    print(f"  → Интервал справа от 0 (α > 0): {right_of_zero} ({100*right_of_zero/total:.1f}%)")

# ============================================================================
# ЯЧЕЙКА 11B: ПРОВЕРКА РОБАСТНОСТИ - ЮЗЕРЫ С α > 0 (RIGHT_OF_ZERO)
# ============================================================================

print("\n\n" + "="*70)
print("ПРОВЕРКА РОБАСТНОСТИ: ЮЗЕРЫ С α > 0")
print("="*70)

# Юзеры, для которых alpha значимо ПОЛОЖИТЕЛЬНЫЙ
right_users = [
    user_id for user_id, stats in interval_stats.items() 
    if stats['position'] == 'right_of_zero'
]

print(f"\nНайдено юзеров с α > 0: {len(right_users)}")

if len(right_users) > 0:
    print(f"Переобучаю {len(right_users)} юзеров (α > 0)...\n")
    
    # Переобучаем
    refit_tasks_right = [
        (user_id, timeseries_data[user_id]['timeseries']) 
        for user_id in right_users
    ]
    
    if PARALLEL_AVAILABLE and N_JOBS != 1:
        refit_results_right = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(bootstrap_with_online_fit)(user_id, ts)
            for user_id, ts in refit_tasks_right
        )
    else:
        refit_results_right = []
        for user_id, ts in tqdm(refit_tasks_right, desc="Refit (α > 0)"):
            result = bootstrap_with_online_fit(user_id, ts)
            refit_results_right.append(result)
    
    # Вычислим новые интервалы для правых
    refit_stats_right = {}
    for user_id, result in refit_results_right:
        alpha_boot = result[:, 1]
        ci_low = np.percentile(alpha_boot, 2.5)
        ci_high = np.percentile(alpha_boot, 97.5)
        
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
    
    print("\n" + "="*70)
    print("СТАТИСТИКА ДОВЕРИТЕЛЬНЫХ ИНТЕРВАЛОВ")
    print("="*70)

    covers_zero = sum(1 for s in refit_stats_right.values() if s['position'] == 'covers_zero')
    left_of_zero = sum(1 for s in refit_stats_right.values() if s['position'] == 'left_of_zero')
    right_of_zero = sum(1 for s in refit_stats_right.values() if s['position'] == 'right_of_zero')

    total = len(refit_stats_right)

    print(f"\nИтого юзеров: {total}")
    print(f"\n Позиция 95% интервала для α:")
    print(f"  ✓ Интервал содержит 0: {covers_zero} ({100*covers_zero/total:.1f}%)")
    print(f"  ← Интервал слева от 0 (α < 0): {left_of_zero} ({100*left_of_zero/total:.1f}%)")
    print(f"  → Интервал справа от 0 (α > 0): {right_of_zero} ({100*right_of_zero/total:.1f}%)")
