#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model


# In[25]:


path = r"D:\DA\Projects\House Price Prediction\Data\Dataset.csv"
df = pd.read_csv(path)
df.head()


# In[3]:


df.info()


# In[4]:


df.describe()


# In[5]:


# scatter plot
plt.scatter(df['area'], df['price'], color = 'blue', marker = '+', alpha = 0.5)
# plt.plot(df[['area']], df.price,  color = 'blue')
plt.title('Area Vs Price')
plt.xlabel('Area')
plt.ylabel('Price')
plt.show()


# In[6]:


reg = linear_model.LinearRegression()
reg.fit(df[['area']].values, df.price)


# In[7]:


reg.predict([[3300]])


# In[8]:


reg.coef_


# In[9]:


reg.intercept_


# In[10]:


plt.scatter(df['area'], df['price'], color = 'blue', marker = '+', alpha = 0.5)
plt.plot(df.area, reg.predict(df[['area']].values), color = 'blue')
plt.title('Area Vs Price')
plt.xlabel('Area')
plt.ylabel('Price')
plt.show()


# In[26]:


data = {
    'area': [2600, 3000, 3200, 3600, 4000, 4100, 2800, 3100, 3400, 3800],
    'bedrooms': [3, 4, 3, 3, 5, 6, 3, 4, 4, 4],
    'age': [20, 15, 18, 30, 8, 8, 12, 25, 10, 15],
    'price': [550000, 565000, 610000, 595000, 760000, 810000, 580000, 570000, 695000, 650000]
}

# DataFrame bana kar CSV mein save karte hain
df_new = pd.DataFrame(data)
path1 = r"D:\DA\Projects\House Price Prediction\Data\ghar.csv"
df_new.to_csv(path1, index=False)


# In[27]:


path1 = r"D:\DA\Projects\House Price Prediction\Data\ghar.csv"
df1  = pd.read_csv(path1)
df1.head()


# In[13]:


df1.info()


# In[14]:


df1.describe()


# In[15]:


import seaborn as sns

# Plotting area vs price
plt.figure(figsize=(10, 6))

# Hue='bedrooms' ka matlab hai ke bedrooms ki tadad ke mutabiq rang badlein gy
sns.scatterplot(data=df1, x='area', y='price', hue='bedrooms', palette='viridis', s=100)

plt.title('Area vs Price (Colored by Bedrooms)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()


# In[16]:


model  = linear_model.LinearRegression()
model.fit(df1[['area', 'bedrooms', 'age']].values, df1.price)


# In[17]:


model.predict([[2500, 2, 0]])


# In[18]:


model.predict([[4000, 4, 30]])


# In[19]:


model.predict([[3200, 3, 10]])


# In[20]:


model.coef_


# In[21]:


model.intercept_


# In[22]:


predicted_values = model.predict(df1[['area', 'bedrooms', 'age']].values)
plt.figure(figsize=(10, 6))
plt.scatter(df1.index, df1.price, color = 'blue', label = 'Actual Price', marker = 'o')
plt.scatter(df1.index, predicted_values, color = 'red', label = 'Predicted Price', marker = 'o')
plt.title('Actual Vs Predicted Prices')
plt.xlabel('Data Point Number')
plt.ylabel('Prices')
plt.legend()
plt.show()


# In[23]:


score = model.score(df1[['area', 'bedrooms', 'age']].values, df1.price)
print(f"Model Accuracy score: {score * 100:.2f}%")


# In[24]:


import pickle

# Maan lijiye aapke model ka variable name 'model' hai. 
# Agar aapne 'regressor' ya 'lr' rakha hai, to wahi likhein.
file_name = "house_price_model.pkl"

# Model ko file mein save (dump) karna
with open(file_name, 'wb') as file:
    pickle.dump(model, file)

print("Mubarak ho! Model '.pkl' file mein save ho gaya hai.")


# In[6]:


get_ipython().system('jupyter nbconvert --to script *.ipynb')


# In[ ]:




