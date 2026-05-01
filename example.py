from pyspark.sql import SparkSession
# Create a SparkSession
spark = SparkSession.builder \
   .appName("PySpark Example") \
   .master("local[1]") \
   .getOrCreate()
# Create a DataFrame
data = [("Alice", 29), ("Bob", 35), ("Cathy", 25)]
columns = ["Name", "Age"]
df = spark.createDataFrame(data, schema=columns)
# Show the DataFrame
df.show()
# Add a new column with age group
from pyspark.sql.functions import when
df = df.withColumn("AgeGroup", when(df.Age < 30, "Young").otherwise("Adult"))
# Filter rows where Age is greater than 30
filtered_df = df.filter(df.Age > 30)
filtered_df.show()
# Stop the SparkSession
spark.stop()