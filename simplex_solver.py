"""
Універсальний розв'язувач задач лінійного програмування симплекс-методом.

Підтримуваний вигляд задачі:
    F = c1*x1 + c2*x2 + ... + cn*xn -> max або min
    A*x <= b, x >= 0, b >= 0

Особливості програми:
    - користувач вводить довільну кількість змінних та обмежень;
    - перевіряється коректність розмірностей матриці A, вектора b та вектора c;
    - використовується Fraction для точних обчислень без накопичення похибок;
    - виводяться всі симплекс-таблиці за ітераціями;
    - для кожної ітерації показується напрямний стовпець, напрямний рядок,
      напрямний елемент та симплекс-відношення;
    - є кнопки для завантаження прикладу, очищення полів і збереження результату.

Обмеження поточної версії:
    - підтримуються лише обмеження виду A*x <= b;
    - усі змінні повинні бути невід'ємними: x >= 0;
    - усі праві частини повинні бути невід'ємними: b >= 0;
    - задачі з обмеженнями >= або = потребують попереднього приведення
      до підтримуваного вигляду або використання методу штучного базису.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Tuple, Literal, Optional
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk


ObjectiveDirection = Literal["max", "min"]


@dataclass
class IterationSnapshot:
    """Зберігає симплекс-таблицю та інформацію про вибір напрямного елемента."""

    tableau: List[List[Fraction]]
    basis: List[int]
    pivot_row: Optional[int] = None
    pivot_col: Optional[int] = None
    entering_variable: Optional[int] = None
    leaving_variable: Optional[int] = None
    pivot_element: Optional[Fraction] = None
    ratios: Optional[List[Tuple[int, Optional[Fraction]]]] = None


@dataclass
class SimplexResult:
    """Результат роботи симплекс-методу."""

    status: str
    optimum: Optional[Fraction]
    solution: List[Fraction]
    iterations: List[IterationSnapshot]
    final_basis: List[int]
    direction: ObjectiveDirection
    objective_coefficients: List[Fraction]


def parse_vector(text: str) -> List[Fraction]:
    """
    Перетворює рядок виду '1, 2, 3/4' або '1; 2; 3/4' у список Fraction.

    Дозволені формати чисел:
        5
        -2
        3/4
        2.5
    """
    values: List[Fraction] = []
    prepared_text = text.replace(";", ",")
    for part in prepared_text.split(","):
        part = part.strip()
        if part:
            try:
                values.append(Fraction(part))
            except Exception as exc:
                raise ValueError(f"Некоректне число: '{part}'. Використовуйте формат 5, -2, 3/4 або 2.5.") from exc
    return values


def parse_matrix(text: str) -> List[List[Fraction]]:
    """Перетворює багаторядковий текст у матрицю коефіцієнтів."""
    rows: List[List[Fraction]] = []
    for line_number, line in enumerate(text.strip().splitlines(), start=1):
        if line.strip():
            row = parse_vector(line)
            if not row:
                raise ValueError(f"Рядок {line_number} матриці A порожній.")
            rows.append(row)
    return rows


def frac_to_str(value: Fraction) -> str:
    """Форматує Fraction без зайвого /1."""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def variable_name(index: int) -> str:
    """Повертає назву змінної за її нульовим індексом."""
    return f"x{index + 1}"


def copy_tableau(tableau: List[List[Fraction]]) -> List[List[Fraction]]:
    """Створює копію симплекс-таблиці."""
    return [row[:] for row in tableau]


def validate_input(c: List[Fraction], A: List[List[Fraction]], b: List[Fraction]) -> None:
    """Перевіряє коректність вхідних даних для підтримуваного класу задач."""
    if not c:
        raise ValueError("Вектор коефіцієнтів цільової функції c не може бути порожнім.")

    if not A:
        raise ValueError("Матриця обмежень A не може бути порожньою.")

    if not b:
        raise ValueError("Вектор правих частин b не може бути порожнім.")

    if len(A) != len(b):
        raise ValueError(
            "Кількість рядків матриці A повинна дорівнювати кількості елементів вектора b. "
            f"Зараз: рядків A = {len(A)}, елементів b = {len(b)}."
        )

    number_of_variables = len(c)
    for row_number, row in enumerate(A, start=1):
        if len(row) != number_of_variables:
            raise ValueError(
                f"Рядок {row_number} матриці A має {len(row)} коефіцієнтів, "
                f"а у цільовій функції {number_of_variables} змінних."
            )

    negative_b = [(i + 1, value) for i, value in enumerate(b) if value < 0]
    if negative_b:
        details = ", ".join(f"b{i}={frac_to_str(value)}" for i, value in negative_b)
        raise ValueError(
            "Для класичного початкового базису всі праві частини b мають бути невід'ємними. "
            f"Виявлено: {details}."
        )


def build_tableau(c: List[Fraction], A: List[List[Fraction]], b: List[Fraction]) -> Tuple[List[List[Fraction]], List[int]]:
    """
    Будує початкову симплекс-таблицю для задачі максимуму:
        F = c*x -> max
        A*x <= b, x >= 0, b >= 0.
    """
    validate_input(c, A, b)

    m = len(A)
    n = len(c)
    tableau: List[List[Fraction]] = []

    for i in range(m):
        slack = [Fraction(0) for _ in range(m)]
        slack[i] = Fraction(1)
        tableau.append([b[i]] + A[i] + slack)

    # Індексний рядок: A0 = 0, для основних змінних -c, для додаткових 0.
    delta = [Fraction(0)] + [-coef for coef in c] + [Fraction(0) for _ in range(m)]
    tableau.append(delta)

    # У початковому базисі перебувають додаткові змінні.
    basis = [n + i for i in range(m)]
    return tableau, basis


def choose_pivot(
    tableau: List[List[Fraction]],
    number_of_constraints: int,
) -> Tuple[Optional[int], Optional[int], Optional[List[Tuple[int, Optional[Fraction]]]]]:
    """
    Вибирає напрямний стовпець і рядок.

    Повертає:
        pivot_row, pivot_col, ratios

    Якщо всі оцінки невід'ємні, pivot_row і pivot_col дорівнюють None.
    Якщо напрямний стовпець є, але немає додатних елементів, задача необмежена.
    """
    delta = tableau[-1]
    min_value = min(delta[1:])

    if min_value >= 0:
        return None, None, None

    pivot_col = delta[1:].index(min_value) + 1

    ratios: List[Tuple[int, Optional[Fraction]]] = []
    candidates: List[Tuple[Fraction, int]] = []

    for row_index in range(number_of_constraints):
        column_value = tableau[row_index][pivot_col]
        if column_value > 0:
            ratio = tableau[row_index][0] / column_value
            ratios.append((row_index, ratio))
            candidates.append((ratio, row_index))
        else:
            ratios.append((row_index, None))

    if not candidates:
        return None, pivot_col, ratios

    # Якщо є однакові відношення, беремо рядок із меншим індексом.
    _, pivot_row = min(candidates, key=lambda item: (item[0], item[1]))
    return pivot_row, pivot_col, ratios


def pivot(tableau: List[List[Fraction]], pivot_row: int, pivot_col: int) -> None:
    """Виконує один крок методу Жордана-Гауса для напрямного елемента."""
    pivot_element = tableau[pivot_row][pivot_col]
    if pivot_element == 0:
        raise ZeroDivisionError("Напрямний елемент не може дорівнювати нулю.")

    tableau[pivot_row] = [value / pivot_element for value in tableau[pivot_row]]

    for i in range(len(tableau)):
        if i == pivot_row:
            continue

        factor = tableau[i][pivot_col]
        if factor != 0:
            tableau[i] = [
                tableau[i][j] - factor * tableau[pivot_row][j]
                for j in range(len(tableau[i]))
            ]


def simplex_core_max(
    c: List[Fraction],
    A: List[List[Fraction]],
    b: List[Fraction],
    max_iter: int = 100,
) -> Tuple[str, Optional[Fraction], List[Fraction], List[IterationSnapshot], List[int]]:
    """Ядро симплекс-методу для задачі максимуму."""
    tableau, basis = build_tableau(c, A, b)
    number_of_constraints = len(A)
    number_of_variables = len(c)

    iterations: List[IterationSnapshot] = []

    for _ in range(max_iter):
        pivot_row, pivot_col, ratios = choose_pivot(tableau, number_of_constraints)

        # Якщо напрямного стовпця немає, план оптимальний.
        if pivot_col is None:
            iterations.append(IterationSnapshot(tableau=copy_tableau(tableau), basis=basis[:]))
            solution = [Fraction(0) for _ in range(number_of_variables)]

            for row_index, variable_index in enumerate(basis):
                if variable_index < number_of_variables:
                    solution[variable_index] = tableau[row_index][0]

            return "optimal", tableau[-1][0], solution, iterations, basis[:]

        # Якщо напрямний стовпець є, але немає напрямного рядка, задача необмежена.
        if pivot_row is None:
            iterations.append(
                IterationSnapshot(
                    tableau=copy_tableau(tableau),
                    basis=basis[:],
                    pivot_col=pivot_col,
                    entering_variable=pivot_col - 1,
                    ratios=ratios,
                )
            )
            return "unbounded", None, [], iterations, basis[:]

        leaving_variable = basis[pivot_row]
        entering_variable = pivot_col - 1
        pivot_element = tableau[pivot_row][pivot_col]

        iterations.append(
            IterationSnapshot(
                tableau=copy_tableau(tableau),
                basis=basis[:],
                pivot_row=pivot_row,
                pivot_col=pivot_col,
                entering_variable=entering_variable,
                leaving_variable=leaving_variable,
                pivot_element=pivot_element,
                ratios=ratios,
            )
        )

        basis[pivot_row] = entering_variable
        pivot(tableau, pivot_row, pivot_col)

    iterations.append(IterationSnapshot(tableau=copy_tableau(tableau), basis=basis[:]))
    return "iteration_limit", None, [], iterations, basis[:]


def simplex_solve(
    c: List[Fraction],
    A: List[List[Fraction]],
    b: List[Fraction],
    direction: ObjectiveDirection = "max",
    max_iter: int = 100,
) -> SimplexResult:
    """
    Розв'язує задачу на max або min.

    Для min використовується перетворення:
        F -> min  =>  -F -> max.
    Обмеження залишаються у підтримуваному вигляді A*x <= b, x >= 0.
    """
    if direction not in ("max", "min"):
        raise ValueError("Напрям оптимізації має бути 'max' або 'min'.")

    validate_input(c, A, b)

    working_c = c if direction == "max" else [-coef for coef in c]
    status, transformed_optimum, solution, iterations, basis = simplex_core_max(
        working_c,
        A,
        b,
        max_iter=max_iter,
    )

    if status == "optimal" and transformed_optimum is not None:
        optimum = transformed_optimum if direction == "max" else -transformed_optimum
    else:
        optimum = None

    return SimplexResult(
        status=status,
        optimum=optimum,
        solution=solution,
        iterations=iterations,
        final_basis=basis,
        direction=direction,
        objective_coefficients=c,
    )


def format_table(snapshot: IterationSnapshot) -> List[str]:
    """Форматує одну симплекс-таблицю у текстовий вигляд."""
    table = snapshot.tableau
    number_of_columns = len(table[0])
    headers = ["Базис", "A0"] + [variable_name(i) for i in range(number_of_columns - 1)]

    lines = ["\t".join(headers)]

    for row_index, row in enumerate(table[:-1]):
        basis_variable = variable_name(snapshot.basis[row_index])
        row_values = [basis_variable] + [frac_to_str(value) for value in row]
        lines.append("\t".join(row_values))

    delta_values = ["Δ"] + [frac_to_str(value) for value in table[-1]]
    lines.append("\t".join(delta_values))

    return lines


def format_pivot_info(snapshot: IterationSnapshot) -> List[str]:
    """Форматує інформацію про напрямний стовпець, рядок та елемент."""
    lines: List[str] = []

    if snapshot.pivot_col is None:
        lines.append("Усі оцінки індексного рядка невід'ємні, тому поточний план оптимальний.")
        return lines

    entering = variable_name(snapshot.entering_variable or 0)
    lines.append(f"Напрямний стовпець: {entering}.")

    if snapshot.ratios is not None:
        ratio_parts: List[str] = []
        for row_index, ratio in snapshot.ratios:
            basis_name = variable_name(snapshot.basis[row_index])
            ratio_text = "не розглядається" if ratio is None else frac_to_str(ratio)
            ratio_parts.append(f"{basis_name}: {ratio_text}")
        lines.append("Симплекс-відношення: " + "; ".join(ratio_parts) + ".")

    if snapshot.pivot_row is None:
        lines.append("У напрямному стовпці немає додатних елементів. Цільова функція необмежена.")
        return lines

    leaving = variable_name(snapshot.leaving_variable or 0)
    lines.append(f"Напрямний рядок: {leaving}.")
    lines.append(f"Напрямний елемент: {frac_to_str(snapshot.pivot_element or Fraction(0))}.")

    return lines


def format_iterations(result: SimplexResult, original_variables: int) -> str:
    """Формує повний текстовий звіт роботи програми."""
    lines: List[str] = []

    lines.append("СИМПЛЕКС-МЕТОД")
    lines.append("=" * 60)
    lines.append(f"Напрям оптимізації: {'максимізація' if result.direction == 'max' else 'мінімізація'}")

    if result.direction == "min":
        lines.append("Для розв'язання задачі на мінімум використано перетворення F' = -F -> max.")

    lines.append(
        "Підтримуваний вигляд задачі: A*x <= b, x >= 0, b >= 0."
    )
    lines.append("")

    for iteration_number, snapshot in enumerate(result.iterations):
        lines.append(f"Ітерація {iteration_number}")
        lines.append("-" * 60)
        lines.extend(format_table(snapshot))
        lines.append("")
        lines.extend(format_pivot_info(snapshot))
        lines.append("")

    lines.append("=" * 60)

    if result.status == "optimal":
        target = "Fmax" if result.direction == "max" else "Fmin"
        lines.append("Оптимальний розв'язок знайдено.")

        for i, value in enumerate(result.solution[:original_variables], start=1):
            lines.append(f"x{i} = {frac_to_str(value)}")

        lines.append(f"{target} = {frac_to_str(result.optimum or Fraction(0))}")

        original_value = sum(
            result.objective_coefficients[i] * result.solution[i]
            for i in range(original_variables)
        )
        lines.append(f"Перевірка значення цільової функції за початковими коефіцієнтами: F = {frac_to_str(original_value)}.")

    elif result.status == "unbounded":
        lines.append("Цільова функція необмежена на області допустимих розв'язків.")
    else:
        lines.append("Досягнуто ліміт ітерацій. Розв'язок не було завершено.")

    return "\n".join(lines)


class SimplexApp(tk.Tk):
    """Графічний інтерфейс програми."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Симплекс-метод: універсальний розв'язувач задач ЛП")
        self.geometry("1050x760")
        self.minsize(900, 650)

        self.direction_var = tk.StringVar(value="max")
        self.last_output = ""

        self.create_widgets()
        self.load_main_example()

    def create_widgets(self) -> None:
        main_frame = ttk.Frame(self, padding=10)
        main_frame.pack(fill="both", expand=True)

        objective_frame = ttk.LabelFrame(main_frame, text="Налаштування задачі")
        objective_frame.pack(fill="x")

        ttk.Label(objective_frame, text="Тип цільової функції:").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ttk.Radiobutton(objective_frame, text="max", variable=self.direction_var, value="max").grid(row=0, column=1, sticky="w", padx=8)
        ttk.Radiobutton(objective_frame, text="min", variable=self.direction_var, value="min").grid(row=0, column=2, sticky="w", padx=8)

        ttk.Label(objective_frame, text="Коефіцієнти цільової функції c:").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        self.c_entry = ttk.Entry(objective_frame)
        self.c_entry.grid(row=1, column=1, columnspan=5, sticky="ew", padx=8, pady=6)

        ttk.Label(objective_frame, text="Матриця A для A*x <= b:").grid(row=2, column=0, sticky="nw", padx=8, pady=6)
        self.A_text = tk.Text(objective_frame, height=6, width=80)
        self.A_text.grid(row=2, column=1, columnspan=5, sticky="ew", padx=8, pady=6)

        ttk.Label(objective_frame, text="Вектор b:").grid(row=3, column=0, sticky="w", padx=8, pady=6)
        self.b_entry = ttk.Entry(objective_frame)
        self.b_entry.grid(row=3, column=1, columnspan=5, sticky="ew", padx=8, pady=6)

        objective_frame.columnconfigure(5, weight=1)

        buttons_frame = ttk.Frame(main_frame)
        buttons_frame.pack(fill="x", pady=10)

        ttk.Button(buttons_frame, text="Розв'язати", command=self.solve).pack(side="left", padx=(0, 8))
        ttk.Button(buttons_frame, text="Очистити", command=self.clear_fields).pack(side="left", padx=8)
        ttk.Button(buttons_frame, text="Зберегти результат у TXT", command=self.save_result).pack(side="left", padx=8)

        output_frame = ttk.LabelFrame(main_frame, text="Результат і симплекс-таблиці за ітераціями")
        output_frame.pack(fill="both", expand=True)

        self.output = scrolledtext.ScrolledText(output_frame, height=24, width=120)
        self.output.pack(fill="both", expand=True, padx=8, pady=8)

        note = (
            "Примітка: програма підтримує задачі виду A*x <= b, x >= 0, b >= 0. "
            "Для обмежень >= або = потрібне попереднє перетворення задачі."
        )
        ttk.Label(main_frame, text=note, foreground="gray").pack(anchor="w", pady=(6, 0))

    def set_input(self, c: str, A: str, b: str, direction: ObjectiveDirection = "max") -> None:
        self.direction_var.set(direction)

        self.c_entry.delete(0, "end")
        self.c_entry.insert(0, c)

        self.A_text.delete("1.0", "end")
        self.A_text.insert("1.0", A)

        self.b_entry.delete(0, "end")
        self.b_entry.insert(0, b)

        self.output.delete("1.0", "end")
        self.last_output = ""

    def load_main_example(self) -> None:
        self.set_input(
            c="20, 30",
            A="1, 0\n0, 1\n1, 3\n3, 4",
            b="100, 30, 120, 240",
            direction="max",
        )

    def load_test_example(self) -> None:
        self.set_input(
            c="3, 2",
            A="1, 1\n1, 0\n0, 1",
            b="4, 2, 3",
            direction="max",
        )

    def clear_fields(self) -> None:
        """Очищує всі поля введення та результат."""
        self.set_input(c="", A="", b="", direction="max")

    def solve(self) -> None:
        """Зчитує дані з інтерфейсу, запускає метод і виводить результат."""
        try:
            c = parse_vector(self.c_entry.get())
            A = parse_matrix(self.A_text.get("1.0", "end"))
            b = parse_vector(self.b_entry.get())
            direction = self.direction_var.get()

            result = simplex_solve(c, A, b, direction=direction)  # type: ignore[arg-type]
            formatted_result = format_iterations(result, len(c))

            self.output.delete("1.0", "end")
            self.output.insert("1.0", formatted_result)
            self.last_output = formatted_result

        except Exception as exc:
            messagebox.showerror("Помилка введення або обчислення", str(exc))

    def save_result(self) -> None:
        """Зберігає останній результат у текстовий файл."""
        current_output = self.output.get("1.0", "end").strip()
        if not current_output:
            messagebox.showwarning("Немає результату", "Спочатку виконайте розрахунок.")
            return

        file_path = filedialog.asksaveasfilename(
            title="Зберегти результат",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )

        if not file_path:
            return

        with open(file_path, "w", encoding="utf-8") as file:
            file.write(current_output)

        messagebox.showinfo("Збережено", "Результат успішно збережено.")


if __name__ == "__main__":
    app = SimplexApp()
    app.mainloop()
