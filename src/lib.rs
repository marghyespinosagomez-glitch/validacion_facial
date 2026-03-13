use std::ffi::{CStr, CString, c_char};
use dlib_face_recognition::*;
use rusqlite::{params, Connection};
use uuid::Uuid;

// Función para medir tiempos
fn tick<R>(name: &str, f: impl FnOnce() -> R) -> R {
    let now = std::time::Instant::now();
    let result = f();
    println!("[{}] elapsed time: {}ms", name, now.elapsed().as_millis());
    result
}

#[no_mangle]
pub unsafe extern "C" fn face_Process(
    texto_ptr: *const c_char,
    path_ptr: *const c_char,
    data_ptr: *const u8,
    data_len: usize,
    is_login: i32
) -> *mut c_char {
    let result = std::panic::catch_unwind(|| {
        if data_ptr.is_null() || path_ptr.is_null() {
            return Err("Punteros nulos recibidos".to_string());
        }

        // 1. Convertir datos
        let image_bytes = unsafe { std::slice::from_raw_parts(data_ptr, data_len) };
        let nombre_usuario = unsafe { CStr::from_ptr(texto_ptr).to_string_lossy().into_owned() };
        let path_db = unsafe { CStr::from_ptr(path_ptr).to_string_lossy().into_owned() };

        // 2. Cargar imagen
        let img = image::load_from_memory(image_bytes)
            .map_err(|e| format!("Error decodificando imagen: {}", e))?;
        let rgb_img = img.to_rgb8();
        let matrix = ImageMatrix::from_image(&rgb_img);

        // 3. Cargar modelos
        let cnn_detector = FaceDetectorCnn::default()
            .map_err(|_| "Error cargando Face Detector".to_string())?;
        let landmarks_predictor = LandmarkPredictor::default()
            .map_err(|_| "Error cargando Landmark Predictor".to_string())?;
        let face_encoder = FaceEncoderNetwork::default()
            .map_err(|_| "Error cargando Face Encoder".to_string())?;

        // 4. Detección
        let face_locations = tick("FaceDetectorCnn", || cnn_detector.face_locations(&matrix));
        if face_locations.is_empty() {
            return Err("NO_FACE_DETECTED".to_string());
        }

        if is_login == 1 {
            // --- MODO CONSULTA (LOGIN) ---
            let mut encontrados = Vec::new();

            for location in face_locations.iter() {
                let landmarks = landmarks_predictor.face_landmarks(&matrix, location);
                let encodings = face_encoder.get_face_encodings(&matrix, &[landmarks], 0);

                if let Some(face_measurements) = encodings.first() {
                    let embedding_vec: Vec<f32> = face_measurements.as_ref().iter().map(|&x| x as f32).collect();
                    // Buscamos coincidencia en la DB
                    if let Ok(Some(nombre)) = buscar_coincidencia(&path_db, embedding_vec) {
                        encontrados.push(nombre);
                    }
                }
            }

            if encontrados.is_empty() {
                Ok("LOGIN_FAILED:No coincide ningún rostro".to_string())
            } else {
                Ok(format!("LOGIN_SUCCESS:{}", encontrados.join(",")))
            }
        } else {
            // --- MODO REGISTRO ---
            if face_locations.len() > 1 {
                return Err("MULTIPLE_FACES_DETECTED_IN_REGISTER".to_string());
            }

            let location = &face_locations[0];
            let landmarks = landmarks_predictor.face_landmarks(&matrix, location);
            let encodings = face_encoder.get_face_encodings(&matrix, &[landmarks], 0);

            if let Some(face_measurements) = encodings.first() {
                let embedding_vec: Vec<f32> = face_measurements.as_ref().iter().map(|&x| x as f32).collect();
                let uuid = save_face(&path_db, &nombre_usuario, embedding_vec)
                    .map_err(|e| format!("Error DB: {}", e))?;
                Ok(format!("REGISTER_SUCCESS:{}", uuid))
            } else {
                Err("COULD_NOT_EXTRACT_EMBEDDING".to_string())
            }
        }
    });

    // 5. Retornar a C (Dart FFI)
    match result {
        Ok(Ok(res)) => CString::new(res).unwrap().into_raw(),
        Ok(Err(e)) => CString::new(format!("ERROR:{}", e)).unwrap().into_raw(),
        Err(_) => CString::new("PANIC_IN_RUST").unwrap().into_raw(),
    }
}

// --- FUNCIONES DE APOYO ---

fn buscar_coincidencia(db_path: &str, target_emb: Vec<f32>) -> Result<Option<String>, String> {
    let conn = Connection::open(db_path).map_err(|e| e.to_string())?;
    let mut stmt = conn.prepare("SELECT name, embedding FROM users").map_err(|e| e.to_string())?;

    let user_iter = stmt.query_map([], |row| {
        let name: String = row.get(0)?;
        let bytes: Vec<u8> = row.get(1)?;
        Ok((name, bytes))
    }).map_err(|e| e.to_string())?;

    for user in user_iter {
        if let Ok((name, bytes)) = user {
            let db_emb: &[f32] = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4)
            };

            // Distancia Euclidiana
            let dist = target_emb.iter().zip(db_emb)
                .map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();

            if dist < 0.6 {
                return Ok(Some(name));
            }
        }
    }
    Ok(None)
}

fn save_face(db_path: &str, name: &str, embedding: Vec<f32>) -> Result<String, String> {
    let conn = Connection::open(db_path).map_err(|e| e.to_string())?;
    let new_uuid = Uuid::new_v4().to_string();

    conn.execute(
        "CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY, 
            uuid TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL
        )", []
    ).map_err(|e| e.to_string())?;

    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            embedding.as_ptr() as *const u8,
            embedding.len() * std::mem::size_of::<f32>()
        )
    };

    conn.execute(
        "INSERT INTO users (uuid, name, embedding) VALUES (?1, ?2, ?3)",
        params![new_uuid, name, bytes]
    ).map_err(|e| e.to_string())?;

    Ok(new_uuid)
}

#[no_mangle]
pub unsafe extern "C" fn free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = CString::from_raw(ptr);
    }
}