# Мой мини-GPT (чистый numpy)

Трансформер с нуля: эмбеддинги, causal self-attention (4 головы), LayerNorm, MLP с GELU,
ручное обратное распространение, оптимизатор Adam. ~108 тыс. параметров. Зависимость одна: numpy.

## Команды
    python mini_gpt.py gradcheck            # проверка градиентов (должно быть OK)
    python mini_gpt.py train                # обучение на data/input.txt
    python mini_gpt.py train steps=5000 d=128 layers=4
    python mini_gpt.py generate "Привет"    # генерация

## Как сделать его умнее
1. Положите свои тексты в data/input.txt. Чем больше (от 1 МБ), тем лучше.
   Сейчас там ~4 тыс. символов, и модель их заучивает (val loss растёт).
2. Увеличьте d / layers / steps. Для больших моделей ставьте PyTorch и GPU,
   numpy на CPU медленный.
3. Следите за val: если он растёт, а loss падает, это переобучение.
