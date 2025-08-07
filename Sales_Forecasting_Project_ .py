#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor


# In[2]:


warnings.filterwarnings('ignore')


# In[3]:


data = pd.read_csv('big_mart_Train.csv')


# In[4]:


data.sample(5)


# ### Find Shape of Our Dataset (Number of Rows And Number of Columns)

# In[5]:


data.shape


# ### Get Information About Our Dataset Like Total Number Rows, Total Number of Columns, Datatypes of Each Column And Memory Requirement

# In[6]:


data.describe()


# ### Check Null Values In The Dataset

# In[7]:


data.isnull().sum()


# In[8]:


per = data.isnull().sum() * 100 / len(data)
print(per)


# ### Taking Care of Duplicate Values

# In[9]:


data.duplicated().any()


# ### Handling The missing Values

# In[10]:


data['Item_Weight']


# In[11]:


data['Outlet_Size']


# ### Univariate Imputation

# In[12]:


mean_weight = data['Item_Weight'].mean()
median_weight = data['Item_Weight'].median()


# In[13]:


print(mean_weight,median_weight)


# In[14]:


data['Item_Weight_mean']=data['Item_Weight'].fillna(mean_weight)
data['Item_Weight_median']=data['Item_Weight'].fillna(median_weight)


# In[15]:


data.head(1)


# In[16]:


print("Original Weight variable variance",data['Item_Weight'].var())
print("Item Weight variance after mean imputation",data['Item_Weight_mean'].var())
print("Item Weight variance after median imputation",data['Item_Weight_median'].var())


# In[17]:


data['Item_Weight'].plot(kind = "kde",label="Original")

data['Item_Weight_mean'].plot(kind = "kde",label = "Mean")

data['Item_Weight_median'].plot(kind = "kde",label = "Median")

plt.legend()
plt.show()


# In[18]:


data[['Item_Weight','Item_Weight_mean','Item_Weight_median']].boxplot()


# In[19]:


data['Item_Weight_interploate']=data['Item_Weight'].interpolate(method="linear")


# In[20]:


data['Item_Weight'].plot(kind = "kde",label="Original")

data['Item_Weight_interploate'].plot(kind = "kde",label = "interploate")

plt.legend()
plt.show()


# In[ ]:





# ### Multivariate Imputaion

# In[21]:


from sklearn.impute import KNNImputer


# In[22]:


knn = KNNImputer(n_neighbors=10,weights="distance")


# In[23]:


data['knn_imputer']= knn.fit_transform(data[['Item_Weight']]).ravel()


# In[24]:


data['Item_Weight'].plot(kind = "kde",label="Original")

data['knn_imputer'].plot(kind = "kde",label = "KNN imputer")

plt.legend()
plt.show()


# In[25]:


data = data.drop(['Item_Weight','Item_Weight_mean','Item_Weight_median','knn_imputer'],axis=1)


# In[26]:


data.head(1)


# In[27]:


data.isnull().sum()


# ### Outlet_Size 

# In[28]:


data['Outlet_Size'].value_counts()


# In[29]:


data['Outlet_Type'].value_counts()


# In[30]:


mode_outlet = data.pivot_table(values='Outlet_Size',columns='Outlet_Type',aggfunc=(lambda x:x.mode()[0]))


# In[31]:


mode_outlet


# In[32]:


missing_values = data['Outlet_Size'].isnull()


# In[33]:


missing_values


# In[34]:


data.loc[missing_values,'Outlet_Size'] = data.loc[missing_values,'Outlet_Type'].apply(lambda x :mode_outlet[x])


# In[35]:


data.isnull().sum()


# ### Item_Fat_Content

# In[36]:


data.columns


# In[37]:


data['Item_Fat_Content'].value_counts()


# In[38]:


data.replace({'Item_Fat_Content':{'Low Fat':'LF','low fat':'LF','reg':'Regular'}},inplace=True)


# In[39]:


data['Item_Fat_Content'].value_counts()


# ### Item_Visibility

# In[40]:


data.columns


# In[41]:


data['Item_Visibility'].value_counts()


# In[42]:


data['Item_Visibility_interpolate']=data['Item_Visibility'].replace(0,np.nan).interpolate(method='linear')


# In[43]:


data.head(1)


# In[44]:


data['Item_Visibility_interpolate'].value_counts()


# In[45]:


data['Item_Visibility'].plot(kind="kde",label="Original")

data['Item_Visibility_interpolate'].plot(kind="kde",color='red',label="Interpolate")

plt.legend()
plt.show()


# In[46]:


data = data.drop('Item_Visibility',axis=1)


# In[47]:


data.head(1)


# ### Item_Type

# In[48]:


data.columns


# In[49]:


data['Item_Type'].value_counts()


# ### Item_Identifier

# In[50]:


data.columns


# In[51]:


data['Item_Identifier'].value_counts().sample(5)


# In[52]:


data['Item_Identifier'] =data['Item_Identifier'].apply(lambda x : x[:2])


# In[53]:


data['Item_Identifier'].value_counts()


# ### Outlet_Establishment_Year

# In[54]:


data.columns


# In[55]:


data['Outlet_Establishment_Year']


# In[ ]:





# In[56]:


import datetime as dt


# In[57]:


current_year = dt.datetime.today().year


# In[58]:


current_year


# In[59]:


data['Outlet_age']= current_year - data['Outlet_Establishment_Year']


# In[60]:


data.head(1)


# In[61]:


data = data.drop('Outlet_Establishment_Year',axis=1)


# In[62]:


data.head()


# ### Handling Categorical Columns

# In[63]:


from sklearn.preprocessing import OrdinalEncoder

data_encoded = data.copy()

cat_cols = data.select_dtypes(include=['object']).columns

for col in cat_cols:
    oe = OrdinalEncoder()
    data_encoded[col]=oe.fit_transform(data_encoded[[col]])
    print(oe.categories_)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[64]:


data_encoded.head(3)


# In[65]:


X = data_encoded.drop('Item_Outlet_Sales',axis=1)
y = data_encoded['Item_Outlet_Sales']


# In[66]:


y


# In[ ]:





# ### Random Forest Regressor

# In[67]:


from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import cross_val_score

rf = RandomForestRegressor(n_estimators=100,random_state=42)
scores = cross_val_score(rf,X,y,cv=5,scoring='r2')
print(scores.mean())


# In[68]:


get_ipython().system('pip install xgboost')


# ### XGBRFRegressor

# In[69]:


from xgboost import XGBRFRegressor

xg = XGBRFRegressor(n_estimators=100,random_state=42)
scores = cross_val_score(xg,X,y,cv=5,scoring='r2')
print(scores.mean())


# ### XGBRFRegressor Feature importances

# In[70]:


xg = XGBRFRegressor(n_estimators=100,random_state=42)

xg1 = xg.fit(X,y)
pd.DataFrame({
    'feature':X.columns,
    'XGBRF_importance':xg1.feature_importances_
    
}).sort_values(by='XGBRF_importance',ascending=False)


# In[71]:


['Item_Visibility_interpolate','Item_Weight_interploate',
'Item_Type','Outlet_Location_Type','Item_Identifier','Item_Fat_Content']


# In[72]:


from xgboost import XGBRFRegressor

xg = XGBRFRegressor(n_estimators=100,random_state=42)
scores = cross_val_score(xg1,X.drop(['Item_Visibility_interpolate','Item_Weight_interploate',
'Item_Type','Outlet_Location_Type','Item_Identifier','Item_Fat_Content'],axis=1),y,cv=5,scoring='r2')
print(scores.mean())


# In[73]:


final_data = X.drop(columns=['Item_Visibility_interpolate','Item_Weight_interploate',
'Item_Type','Outlet_Location_Type','Item_Identifier','Item_Fat_Content'],axis=1)


# In[74]:


final_data


# In[ ]:





# ### Best Model

# In[75]:


from xgboost import XGBRFRegressor


# In[76]:


xg_final = XGBRFRegressor()


# In[77]:


xg_final.fit(final_data,y)


# In[78]:


from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# In[79]:


X_train,X_test,y_train,y_test = train_test_split(final_data,y,
                                                 test_size=0.20,
                                                 random_state=42)


# In[80]:


xg_final.fit(X_train,y_train)


# In[81]:


y_pred = xg_final.predict(X_test)


# In[82]:


mean_absolute_error(y_test,y_pred)


# ### Prediction on Unseen Data

# In[83]:


pred = xg_final.predict(np.array([[141.6180,9.0,1.0,1.0,24]]))[0]
print(pred)


# In[84]:


print(f"Sales Value is between {pred-714.42} and {pred+714.42}")


# ### Save Model Using Joblib

# In[85]:


import joblib


# In[86]:


joblib.dump(xg_final,'bigmart_model')


# In[87]:


model = joblib.load('bigmart_model')


# In[88]:


pred = model.predict(np.array([[141.6180,9.0,1.0,1.0,24]]))[0]
print(pred)


# In[89]:


print(f"Sales Value is between {pred-714.42} and {pred+714.42}")


# ### GUI

# In[90]:


import numpy as np
import datetime as dt
from tkinter import *
import joblib
current_year = dt.datetime.today().year
def show_entry_fields():
    p1=float(e1.get())
    #p4=float(e4.get())
    
    text = clicked.get()
    if text == "OUT010":
        p2=0
        print(p2)
    elif text=="OUT013":
        p2=1
        print(p2)
    elif text=="OUT017":
        p2=2
        print(p2)
    elif text=="OUT018":
        p2=3
        print(p2)
    elif text=="OUT019":
        p2=4
        print(p2)
    elif text=="OUT027":
        p2=5
        print(p2)
    elif text=="OUT035":
        p2=6
        print(p2)
    elif text=="OUT045":
        p2=7
        print(p2)
    elif text=="OUT046":
        p2=8
        print(p2)
    elif text=="OUT049":
        p2=9
        print(p2)
    text0 = clicked0.get()
    if text0 == "High":
        p3=0
        print(p3)
    elif text0=="Medium":
        p3=1
        print(p3)
    elif text0=="Small":
        p3=2
        print(p3)
        
    text1 = clicked1.get()
    if text1 == "Supermarket Type1":
        p4=1
        print(p4)
    elif text1=="Supermarket Type2":
        p4=2
        print(p4)
    elif text1=="Supermarket Type3":
        p4=3
        print(p4)
    elif text1=="Grocery Store":
        p4=0
        print(p4)
    
    p5=current_year - int(e5.get())
    print(p5)
    
    model = joblib.load('bigmart_model')
    result=model.predict(np.array([[p1,p2,p3,p4,p5]]))
    Label(master, text="Sales Amount is in between").grid(row=8)
    Label(master, text=float(result) -714.42 ).grid(row=10)
    Label(master, text="and").grid(row=11)
    Label(master, text=float(result) + 714.42) .grid(row=12)
    print("Sales amount", result)
    
master = Tk()
master.title("Big Mart Sales Prediction using Machine Learning")


label = Label(master, text = " Big Mart Sales Prediction using ML"
                          , bg = "black", fg = "white"). \
                               grid(row=0,columnspan=2)

# Item_MRP	Outlet_Identifier	Outlet_Size	Outlet_Type	Outlet_age
Label(master, text="Item_MRP").grid(row=1)
Label(master, text="Outlet_Identifier").grid(row=2)
Label(master, text="Outlet_Size").grid(row=3)
Label(master, text="Outlet_Type").grid(row=4)
Label(master, text="Outlet_Establishment_Year").grid(row=5)


clicked = StringVar()
options = ['OUT010', 'OUT013', 'OUT017', 'OUT018', 'OUT019', 'OUT027',
       'OUT035', 'OUT045', 'OUT046', 'OUT049']

clicked0 = StringVar()

options0 = ['High', 'Medium', 'Small']

clicked1 = StringVar()
options1 = ['Grocery Store', 'Supermarket Type1', 'Supermarket Type2',
       'Supermarket Type3']

e1 = Entry(master)

e2 = OptionMenu(master , clicked , *options )
e2.configure(width=15)


e3 = OptionMenu(master , clicked0 , *options0 )
e3.configure(width=15)


e4 = OptionMenu(master , clicked1 , *options1 )
e4.configure(width=15)

e5 = Entry(master)


e1.grid(row=1, column=1)
e2.grid(row=2, column=1)
e3.grid(row=3, column=1)
e4.grid(row=4, column=1)
e5.grid(row=5, column=1)



Button(master, text='Predict', command=show_entry_fields).grid()

mainloop()


# In[ ]:





# In[91]:


import numpy as np
import datetime as dt
from tkinter import *
import joblib
current_year = dt.datetime.today().year
def show_entry_fields():
    p1=float(e1.get())
    #p4=float(e4.get())
    
    text = clicked.get()
    if text == "OUT010":
        p2=0
        print(p2)
    elif text=="OUT013":
        p2=1
        print(p2)
    elif text=="OUT017":
        p2=2
        print(p2)
    elif text=="OUT018":
        p2=3
        print(p2)
    elif text=="OUT019":
        p2=4
        print(p2)
    elif text=="OUT027":
        p2=5
        print(p2)
    elif text=="OUT035":
        p2=6
        print(p2)
    elif text=="OUT045":
        p2=7
        print(p2)
    elif text=="OUT046":
        p2=8
        print(p2)
    elif text=="OUT049":
        p2=9
        print(p2)
    text0 = clicked0.get()
    if text0 == "High":
        p3=0
        print(p3)
    elif text0=="Medium":
        p3=1
        print(p3)
    elif text0=="Small":
        p3=2
        print(p3)
        
    text1 = clicked1.get()
    if text1 == "Supermarket Type1":
        p4=1
        print(p4)
    elif text1=="Supermarket Type2":
        p4=2
        print(p4)
    elif text1=="Supermarket Type3":
        p4=3
        print(p4)
    elif text1=="Grocery Store":
        p4=0
        print(p4)
    
    p5=current_year - int(e5.get())
    print(p5)
    
    model = joblib.load('bigmart_model')
    result=model.predict(np.array([[p1,p2,p3,p4,p5]]))
    Label(master, text="Sales").grid(row=8)
    Label(master, text=result).grid(row=10)
    print("Sales amount", result)
    
master = Tk()
master.title("Big Mart Sales Prediction using Machine Learning")


label = Label(master, text = " Big Mart Sales Prediction using ML"
                          , bg = "black", fg = "white"). \
                               grid(row=0,columnspan=2)

# Item_MRP	Outlet_Identifier	Outlet_Size	Outlet_Type	Outlet_age
Label(master, text="Item_MRP").grid(row=1)
Label(master, text="Outlet_Identifier").grid(row=2)
Label(master, text="Outlet_Size").grid(row=3)
Label(master, text="Outlet_Type").grid(row=4)
Label(master, text="Outlet_Establishment_Year").grid(row=5)


clicked = StringVar()
options = ['OUT010', 'OUT013', 'OUT017', 'OUT018', 'OUT019', 'OUT027',
       'OUT035', 'OUT045', 'OUT046', 'OUT049']

clicked0 = StringVar()

options0 = ['High', 'Medium', 'Small']

clicked1 = StringVar()
options1 = ['Grocery Store', 'Supermarket Type1', 'Supermarket Type2',
       'Supermarket Type3']

e1 = Entry(master)

e2 = OptionMenu(master , clicked , *options )
e2.configure(width=15)


e3 = OptionMenu(master , clicked0 , *options0 )
e3.configure(width=15)


e4 = OptionMenu(master , clicked1 , *options1 )
e4.configure(width=15)

e5 = Entry(master)


e1.grid(row=1, column=1)
e2.grid(row=2, column=1)
e3.grid(row=3, column=1)
e4.grid(row=4, column=1)
e5.grid(row=5, column=1)



Button(master, text='Predict', command=show_entry_fields).grid()

mainloop()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[92]:


#for practice


# In[93]:


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
data[['Item_MRP', 'Item_Visibility_interpolate', 'Outlet_age']] = scaler.fit_transform(data[['Item_MRP', 'Item_Visibility_interpolate', 'Outlet_age']])


# In[94]:


import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor


# In[95]:


import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Example DataFrame
X = pd.DataFrame({
    'feature1': [1, 2, 3, 4, 5],
    'feature2': [2, 3, 4, 5, 6],
    'feature3': [5, 6, 7, 8, 9]
})

# Calculating VIF
vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]

print(vif_data)


# In[ ]:





# In[ ]:





# In[96]:


from sklearn.linear_model import Ridge, Lasso
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1)
ridge.fit(X_train, y_train)
lasso.fit(X_train, y_train)


# In[ ]:





# In[ ]:




