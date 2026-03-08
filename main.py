import os
import sys
from pyspark import SparkContext, SparkConf
from pyspark.sql import SparkSession
from pyspark.sql.types import *
from pyspark.sql import functions as F


python_path = sys.executable
os.environ['PYSPARK_PYTHON'] = python_path
os.environ['PYSPARK_DRIVER_PYTHON'] = python_path


conf = SparkConf().setAppName("retail_analysis").setMaster("local[*]")
sc = SparkContext(conf=conf)
spark = SparkSession(sc)



print("\n1.1 Загрузка данных:")

with open("retail_store_sales.csv", "r", encoding="utf-8") as f:
    lines = f.readlines()

rdd = sc.parallelize(lines)
header = rdd.first()
print(f"Заголовок: {header}")

data_rdd = rdd.filter(lambda line: line != header) \
    .map(lambda line: line.strip().split(','))

original_columns = header.strip().split(',')
df_raw = spark.createDataFrame(data_rdd, schema=original_columns)

print("\nПервые 5 строк исходных данных:")
df_raw.show(5)

print("\nСхема исходных данных:")
df_raw.printSchema()


print("\n1.2 Преобразование названий столбцов в snake_case:")


def to_snake_case(column_name):
    return column_name.lower().replace(' ', '_').replace('-', '_')


new_columns = {col: to_snake_case(col) for col in df_raw.columns}

for old_name, new_name in new_columns.items():
    df_raw = df_raw.withColumnRenamed(old_name, new_name)

print("Новые названия столбцов:")
print(df_raw.columns)


print("\n1.3 Преобразование типов данных:")


def convert_types(row):
    try:
        if len(row) < 11:
            return None

        return (
            str(row[0]) if row[0] else None,  # transaction_id
            str(row[1]) if row[1] else None,  # customer_id
            str(row[2]) if row[2] else None,  # category
            str(row[3]) if row[3] else None,  # item
            float(row[4]) if row[4] and row[4] != "" else None,  # price_per_unit
            int(float(row[5])) if row[5] and row[5] != "" else None,  # quantity
            float(row[6]) if row[6] and row[6] != "" else None,  # total_spent
            str(row[7]) if row[7] else None,  # payment_method
            str(row[8]) if row[8] else None,  # location
            str(row[9]) if row[9] else None,  # transaction_date
            str(row[10]) if len(row) > 10 and row[10] else None  # discount_applied
        )
    except Exception as e:
        return None


typed_rdd = df_raw.rdd.map(convert_types).filter(lambda x: x is not None)

schema = StructType([
    StructField("transaction_id", StringType(), True),
    StructField("customer_id", StringType(), True),
    StructField("category", StringType(), True),
    StructField("item", StringType(), True),
    StructField("price_per_unit", DoubleType(), True),
    StructField("quantity", IntegerType(), True),
    StructField("total_spent", DoubleType(), True),
    StructField("payment_method", StringType(), True),
    StructField("location", StringType(), True),
    StructField("transaction_date", StringType(), True),
    StructField("discount_applied", StringType(), True)
])

df = spark.createDataFrame(typed_rdd, schema)

print("Новая схема с правильными типами:")
df.printSchema()

print("\nПервые 5 строк после преобразования типов:")
df.show(5)



print("ЗАДАНИЕ 2: ОЧИСТКА И ВАЛИДАЦИЯ ДАННЫХ")


def count_nulls(df, column_name):
    return df.filter(F.col(column_name).isNull()).count()


print("\n2.0 Начальное количество пропусков:")
for col in ["price_per_unit", "item", "quantity", "total_spent", "category"]:
    null_count = count_nulls(df, col)
    print(f"  {col}: {null_count} пропусков")

print("\n2.1 Восстановление price_per_unit:")

df = df.withColumn(
    "price_per_unit",
    F.when(
        (F.col("price_per_unit").isNull()) &
        (F.col("total_spent").isNotNull()) &
        (F.col("quantity").isNotNull()) &
        (F.col("quantity") != 0),
        F.round(F.col("total_spent") / F.col("quantity"), 2)
    ).otherwise(F.col("price_per_unit"))
)

print(f"После восстановления: {count_nulls(df, 'price_per_unit')} пропусков")

print("\n2.2 Восстановление названий товаров:")

# Создаем справочник товаров
catalog = df.select("category", "item", "price_per_unit") \
    .filter(
    (F.col("item").isNotNull()) &
    (F.col("price_per_unit").isNotNull())
) \
    .dropDuplicates(["category", "price_per_unit"])

print(f"Создан справочник с {catalog.count()} уникальными товарами")
print("Пример справочника:")
catalog.show(5)

# Восстанавливаем item через join
df_with_catalog = df.alias("transactions") \
    .join(
    catalog.alias("catalog"),
    (F.col("transactions.category") == F.col("catalog.category")) &
    (F.col("transactions.price_per_unit") == F.col("catalog.price_per_unit")),
    "left"
) \
    .select(
    F.col("transactions.*"),
    F.col("catalog.item").alias("catalog_item")
)

df = df_with_catalog.withColumn(
    "item",
    F.when(
        F.col("item").isNull() & F.col("catalog_item").isNotNull(),
        F.col("catalog_item")
    ).otherwise(F.col("item"))
).drop("catalog_item")

print(f"После восстановления: {count_nulls(df, 'item')} пропусков")

print("\n2.3 Восстановление quantity и total_spent:")

df = df.withColumn(
    "total_spent",
    F.when(
        (F.col("total_spent").isNull()) &
        (F.col("quantity").isNotNull()) &
        (F.col("price_per_unit").isNotNull()),
        F.round(F.col("quantity") * F.col("price_per_unit"), 2)
    ).otherwise(F.col("total_spent"))
)

df = df.withColumn(
    "quantity",
    F.when(
        (F.col("quantity").isNull()) &
        (F.col("total_spent").isNotNull()) &
        (F.col("price_per_unit").isNotNull()) &
        (F.col("price_per_unit") != 0),
        F.round(F.col("total_spent") / F.col("price_per_unit")).cast("int")
    ).otherwise(F.col("quantity"))
)

print(f"После восстановления:")
print(f"  quantity пропусков: {count_nulls(df, 'quantity')}")
print(f"  total_spent пропусков: {count_nulls(df, 'total_spent')}")


print("\n2.4 Удаление оставшихся пропусков:")

before_count = df.count()

df_clean = df.filter(
    (F.col("category").isNotNull()) &
    (F.col("quantity").isNotNull()) &
    (F.col("total_spent").isNotNull()) &
    (F.col("price_per_unit").isNotNull())
)

after_count = df_clean.count()
removed = before_count - after_count

print(f"Строк до удаления: {before_count}")
print(f"Строк после удаления: {after_count}")
print(f"Удалено строк: {removed}")

df = df_clean



print("ЗАДАНИЕ 3: РАЗВЕДОЧНЫЙ АНАЛИЗ ДАННЫХ")


# ========== 3.1 Самые популярные категории ==========
print("\n3.1 Топ-5 категорий по количеству проданных единиц:")

popular_categories = df.groupBy("category") \
    .agg(F.sum("quantity").alias("total_quantity")) \
    .orderBy(F.desc("total_quantity")) \
    .limit(5)

popular_categories.show(truncate=False)


print("\n3.2 Анализ среднего чека:")

avg_by_payment = df.groupBy("payment_method") \
    .agg(F.round(F.avg("total_spent"), 2).alias("avg_total_spent")) \
    .orderBy(F.desc("avg_total_spent"))

print("Средний чек по методам оплаты:")
avg_by_payment.show(truncate=False)

avg_by_location = df.groupBy("location") \
    .agg(F.round(F.avg("total_spent"), 2).alias("avg_total_spent")) \
    .orderBy(F.desc("avg_total_spent"))

print("\nСредний чек по местам:")
avg_by_location.show(truncate=False)


print("ЗАДАНИЕ 4: ГЕНЕРАЦИЯ ПРИЗНАКОВ")

print("\n4.1 Добавление временных признаков:")


def get_day_of_week(date_str):
    from datetime import datetime
    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
        days = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
        return days[date_obj.weekday()]
    except:
        return None


day_of_week_udf = F.udf(get_day_of_week, StringType())


def get_month(date_str):
    from datetime import datetime
    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
        months = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн",
                  "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"]
        return months[date_obj.month - 1]
    except:
        return None


month_udf = F.udf(get_month, StringType())

df = df.withColumn("day_of_week", day_of_week_udf(F.col("transaction_date")))
df = df.withColumn("transaction_month", month_udf(F.col("transaction_date")))

print("Первые 5 строк с новыми признаками:")
df.select("transaction_date", "day_of_week", "transaction_month").show(5)

# ========== 4.2 Продажи по дням недели ==========
print("\n4.2 Средняя сумма продаж по дням недели:")

# Словарь для маппинга
day_map = {
    "Пн": 1, "Вт": 2, "Ср": 3, "Чт": 4,
    "Пт": 5, "Сб": 6, "Вс": 7
}

# Создаем колонку с номером дня через последовательные when
day_num_col = None
for day, num in day_map.items():
    condition = F.col("day_of_week") == day
    if day_num_col is None:
        day_num_col = F.when(condition, num)
    else:
        day_num_col = day_num_col.when(condition, num)

day_num_col = day_num_col.otherwise(8)

df_with_day = df.withColumn("day_num", day_num_col)

sales_by_day = df_with_day.groupBy("day_of_week", "day_num") \
    .agg(F.round(F.avg("total_spent"), 2).alias("avg_sales")) \
    .orderBy("day_num") \
    .drop("day_num")

sales_by_day.show()

# ========== 4.3 Продажи по месяцам ==========
print("\n4.3 Средняя сумма продаж по месяцам:")

month_map = {
    "Янв": 1, "Фев": 2, "Мар": 3, "Апр": 4,
    "Май": 5, "Июн": 6, "Июл": 7, "Авг": 8,
    "Сен": 9, "Окт": 10, "Ноя": 11, "Дек": 12
}

month_num_col = None
for month, num in month_map.items():
    condition = F.col("transaction_month") == month
    if month_num_col is None:
        month_num_col = F.when(condition, num)
    else:
        month_num_col = month_num_col.when(condition, num)

month_num_col = month_num_col.otherwise(13)

df_with_month = df.withColumn("month_num", month_num_col)

sales_by_month = df_with_month.groupBy("transaction_month", "month_num") \
    .agg(F.round(F.avg("total_spent"), 2).alias("avg_sales")) \
    .orderBy("month_num") \
    .drop("month_num")

sales_by_month.show()

print("\n4.4 Customer Lifetime Value (CLV) - Топ-10 клиентов:")

clv = df.groupBy("customer_id") \
    .agg(F.round(F.sum("total_spent"), 2).alias("clv")) \
    .orderBy(F.desc("clv")) \
    .limit(10)

clv.show(truncate=False)

print("\n" + "=" * 80)
print("АНАЛИЗ ЗАВЕРШЕН!")


sc.stop()