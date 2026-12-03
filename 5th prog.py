
import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    'Student': list('ABCDEFGH'),
    'Study_Hours': [2,4,5,3,6,7,1,5],
    'Marks': [45,60,72,55,85,90,35,78]
})

print(df)
print("Mean:", df.Marks.mean())
print("Median:", df.Marks.median())
print("Mode:", df.Marks.mode().tolist())
print("Standard Deviation:", df.Marks.std())

plt.hist(df.Marks)
plt.title("Distribution of Marks")
plt.xlabel("Marks")
plt.ylabel("Number of Students")
plt.show()

plt.boxplot(df.Marks)
plt.title("Boxplot of Marks")
plt.ylabel("Marks")
plt.show()

plt.scatter(df.Study_Hours, df.Marks)
plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()
