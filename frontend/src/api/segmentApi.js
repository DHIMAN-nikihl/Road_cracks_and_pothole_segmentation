import axios from 'axios';

const API_BASE_URL =
  'https://road-cracks-and-pothole-segmentation.onrender.com';

export async function segmentImage(file) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await axios.post(`${API_BASE_URL}/api/segment`, formData);
  return response.data;
}