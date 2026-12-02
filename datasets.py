import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Configuración
N_CELLS_PER_SAMPLE = 5000
RANDOM_SEED = 42
VERBOSE = True

# Marcadores
MARKERS_BLAST = ['SSC-A','CD45','CD34','CD117']
MARKERS_TUBE1 = ['FSC-A','SSC-A','CD7','CD56','CD34','CD117','CD33','HLA-DR','CD13','CD45']
MARKERS_TUBE2 = ['FSC-A','SSC-A','CD15','CD22','CD34','CD117','CD19','HLA-DR','CD13','CD45']
MARKERS_TUBE3 = ['FSC-A','SSC-A','CD36','CD14','CD34','CD117','CD11b','HLA-DR','CD13','CD45']
MARKERS_TUBE4 = ['FSC-A','SSC-A','CD2','CD133','CD34','CD117','CD33','HLA-DR','CD13','CD45']

LAIP_TUBES = {
  "P1": MARKERS_TUBE1,
  "P2": MARKERS_TUBE2,
  "P3": MARKERS_TUBE3,
  "P4": MARKERS_TUBE4,
}

def _safe_stratified_split(data, ratio, stratify_col, seed = RANDOM_SEED):
  """
  Divide un conjunto de datos de manera estratificada si es posible mediante la columna stratify_col

  Args:
    data (pd.DataFrame): DataFrame con los datos
    ratio (float): Proporción de datos a dividir 
    stratify_col (str): Columna del DataFrame utilizado para stratify 
    seed (int): Semilla a utilizar

  Returns:
    tuple[pd.DataFrame, pd.DataFrame]
  """
  if ratio is None or ratio <= 0 or len(data) == 0:
    return data, data.iloc[0:0]
  if ratio >= 1 or len(data) == 1:
    return data.iloc[0:0], data
  can_stratify = data[stratify_col] if data[stratify_col].value_counts().min() >= 2 else None
  return train_test_split(
    data,
    test_size=ratio,
    random_state=seed,
    shuffle=True,
    stratify=can_stratify
  )

def split_by_patient(db_path, test_ratio, validation_ratio, tube=None, verbose=VERBOSE): 
  """
  Divide los ficheros de sample_info.csv en tres dataframes para entrenamiento, 
  validación y test, sin separar las muestras de un mismo paciente entre los conjuntos
  para evitar data leakage. Opcionalmente, tiene en cuenta solo los ficheros de del tubo "tube"

  Args:
    directory (Path): Ruta del directorio con los datos correspondientes
    test_ratio (float): Proporción de datos de test sobre el conjunto de pacientes 
    validation_ratio (float): Proporción de datos de validación sobre el conjunto restante anterior 
    tube (str): Tubo a filtrar, None si no se filtra

  Returns:
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (df_train, df_val, df_test)
  """
  data = pd.read_csv(db_path / 'sample_info.csv')
  file_ids = data[f'{db_path.name}_ID'].str.split('_')
  data['patient_id'] = file_ids.str[1]
  if tube is not None:
    data = data[data['tube'] == tube]
  df_unique = data.drop_duplicates(subset=['patient_id'], keep='first')

  df_train_val, df_test = _safe_stratified_split(df_unique, test_ratio, 'sample_type')
  df_train, df_validation = _safe_stratified_split(df_train_val, validation_ratio, 'sample_type')

  # Generalizar a todos los ficheros de un mismo paciente
  df_train = data[data['patient_id'].isin(df_train['patient_id'])]
  df_validation = data[data['patient_id'].isin(df_validation['patient_id'])]
  df_test =  data[data['patient_id'].isin(df_test['patient_id'])]
  
  # Muestra el reparto de ficheros por conjunto
  if verbose:
    for name, df in [("Train", df_train), ("Validation", df_validation), ("Test", df_test)]:
      counts = df['sample_type'].value_counts().to_dict()
      print(f"{name} (Total: {len(df)}) -> {counts}")

  return df_train, df_validation, df_test

def normalize_marker_name(col_name):
  """
  Extrae el nombre base del marcador eliminando el sufijo del fluoróforo
  """
  return col_name.strip().split(' ')[0]

def read_cells(db_path, sample_id, markers, label):
  """
  Carga los datos de citometría para unos marcadores concretos, estandarizando 
  los nombres y su etiqueta correspondiente

  Args:
    db_path (Path): Ruta al directorio que contiene los datos
    sample_id (int): Id del fichero 
    markers (list[str]): Lista con los marcadores a extraer
    label (List[str]): Lista con las etiquetas a extraer
  Returns:
    tuple[pd.DataFrame, pd.DataFrame]: (features, labels)
  """ 
  features = pd.read_csv(db_path / 'CSV' / f'{sample_id}.csv', usecols=lambda col: normalize_marker_name(col) in markers)
  features.columns = [normalize_marker_name(col) for col in features.columns]
  features = features[markers]
  labels = pd.read_csv(db_path / 'labels' / f'{sample_id}.csv', usecols=label)
  return features, labels

LABEL_BLAST = ['Blast']
LABEL_LAIP = ['Blast', 'LAIP']

def load_blast_sample(db_path, sample_id, markers):
  """
  Carga los datos de un fichero BLAST

  Args:
    db_path (Path): Ruta al directorio que contiene los datos
    sample_id (int): Id del fichero 
    markers (list[str]): Lista con los marcadores a extraer

  Returns:
    tuple[pd.DataFrame, pd.DataFrame]: (features, labels)
  """
  features, labels = read_cells(db_path, sample_id, markers, LABEL_BLAST)
  return features, labels
 
def load_laip_sample(db_path, sample_id, markers):
  """
  Carga los datos de un fichero LAIP, descarta las células No-Blastos

  Args:
    db_path (Path): Ruta al directorio que contiene los datos
    sample_id (int): Id del fichero 
    markers (list[str]): Lista con los marcadores a extraer

  Returns:
    tuple[pd.DataFrame, pd.DataFrame]: (features, labels)
  """
  features, labels = read_cells(db_path, sample_id, markers, LABEL_LAIP)
  mask = labels[LABEL_BLAST[0]] == 1
  labels = labels.drop(columns=LABEL_BLAST[0])
  idx = labels[mask].index
  return features.loc[idx], labels.loc[idx]

def sample_balanced(k, label, target_col):
  """
  Obtiene una muestra de tamaño máximo k con clases binarias balanceadas.
  
  Args:
    k (int): Número máximo de células a muestrar.
    data (pd.DataFrame): DataFrame con las etiquetas del conjunto a muestrear

  Returns:
    idx: indices que conforman la muestra
    Devuelve None si no se consiguieron muestras 
  """
  idx_pos = label[label[target_col] == 1].index
  idx_neg = label[label[target_col] == 0].index
  n_per_class = min(k // 2, len(idx_pos), len(idx_neg))

  if n_per_class == 0:
    return None
  
  sampled_pos = idx_pos.to_series().sample(n_per_class, random_state=42).values
  sampled_neg = idx_neg.to_series().sample(n_per_class, random_state=42).values
  idx = np.concatenate([sampled_pos, sampled_neg])
  np.random.default_rng(42).shuffle(idx)
  return idx


def build_set(all_files, db_path, load_sample, markers, balanced=False, n=N_CELLS_PER_SAMPLE):
  """
  Construye las matrices NumPy (X, y) a partir de un subconjunto de muestras de tamaño n.

  Args:
    all_files (pd.DataFrame): DataFrame que contiene los identificadores de los ficheros
    db_path (Path): Ruta base del dataset
    load_sample (function): Función para la de carga de datos
    markers (list[str]): Lista de marcadores a extraer
    balanced (boolean): True si el conjunto se debe balancear
    n (int): Número de células a submuestrear por cada muestra

  Returns:
  """
  filenames = all_files.iloc[:, 0]
  
  x_features = []
  y_labels = []

  for row in filenames:
    try:
      data, labels = load_sample(db_path, row, markers)
    except KeyError as e:
      print(f"Muestra {row} omitida: falta el marcador {e}")
      continue
    k = min(n, len(data.index))
    if balanced:
      idx = sample_balanced(k, labels, labels.columns[-1])
      if idx is None:
        continue
    else:  
      idx = data.sample(k, axis=0, random_state=42).index # desbalanceado
    x_features.append(data.loc[idx])
    y_labels.append(labels.loc[idx, [labels.columns[-1]]])
    
  X = pd.concat(x_features, ignore_index=True).values.astype(np.float32)
  y = pd.concat(y_labels, ignore_index=True).values.astype(np.uint8)
  return X, y

def _create(db_path, test_ratio, val_ratio, load, markers, output_dir, save, tube=None): 
  """
  Crea los conjuntos de entrenamiento, validación y test sobre un conjunto de datos y 
  los guarda en el directorio output_dir si se indica

  Args:
    db_path (Path): Nombre del directorio correspondiente a la base de datos
    test_ratio (float): Ratio de división para el conjunto de testing
    val_ratio (float): Ratio de división para el conjunto de validación sobre el restante anterior
    load (function): Función de carga de los datos
    output_dir (str): Directorio donde guardar los conjuntos
    save (boolean): True para guardar los conjuntos
    tube (str | None): Tubo para filtrar si procede
  """
  train_ids, validation_ids, test_ids = split_by_patient(db_path, test_ratio, val_ratio, tube) 

  has_val = val_ratio is not None and val_ratio > 0
  has_test = test_ratio is not None and test_ratio > 0

  x_train, y_train = build_set(train_ids, db_path, load, markers, balanced=True)
  x_validation, y_validation = build_set(validation_ids, db_path, load, markers) if has_val else (None, None)
  x_test, y_test = build_set(test_ids, db_path, load, markers) if has_test else (None, None)
    
  if save and output_dir is not None:
    if tube is not None:
      output_dir = output_dir / tube
    os.makedirs(db_path / output_dir, exist_ok=True)
    np.savez_compressed(db_path / output_dir / "train.npz", X=x_train, y=y_train)
    if has_val: np.savez_compressed(db_path / output_dir / "validation.npz", X=x_validation, y=y_validation)
    if has_test: np.savez_compressed(db_path / output_dir / "test.npz",  X=x_test,  y=y_test)

def create_datasets_BLAST(db_path, test_ratio, val_ratio, output_dir=None, save=False):
  """
  Crea los conjuntos de datos de entrenamiento, validación y test sobre BLAST
  y si los guarda si se indica. 

  Args:
    db_path (Path): Nombre del directorio correspondiente a la base de datos
    test_ratio (float): Ratio de división para el conjunto de testing
    val_ratio (float): Ratio de división para el conjunto de validación sobre el restante anterior
    output_dir (str): Directorio donde guardar los conjuntos
    save (boolean): True para guardar los conjuntos
  """
  _create(db_path, test_ratio, val_ratio, load_blast_sample, MARKERS_BLAST, output_dir, save=save)

def create_datasets_LAIP(db_path, test_ratio, val_ratio, output_dir=None, save=False):
  """
  Crea los conjuntos de datos de entrenamiento, validación y test sobre LAIP
  y si los guarda si se indica. 

  Args:
    db_path (Path): Nombre del directorio correspondiente a la base de datos
    output_dir (str): Directorio donde guardar los conjuntos
    save (boolean): True para guardar los conjuntos
  """
  for tube_name, tube_markers in LAIP_TUBES.items():
    _create(db_path, test_ratio, val_ratio, load_laip_sample, tube_markers, output_dir, save=save, tube=tube_name)

path = Path('.')
output = Path('data-con-LAIP-test')
create_datasets_BLAST(path / 'BLAST110', None, 0.2, output_dir = output, save=True)
#create_datasets_LAIP(path / 'LAIP29', 0.2, 0.2, output_dir = output, save=False)