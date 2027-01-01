export interface StateFallbackInfo {
  demand: string;
  supply: string;
  trucks: number;
  coldStorage: string;
  urgency: "low" | "medium" | "high";
  primaryHub: string;
  topCrops: string[];
}

const stateData: Record<string, StateFallbackInfo> = {
  Punjab: { demand: "Low", supply: "Very High", trucks: 145, coldStorage: "Available", urgency: "low", primaryHub: "Amritsar", topCrops: ["Wheat", "Basmati Rice"] },
  Haryana: { demand: "Medium", supply: "Very High", trucks: 112, coldStorage: "Available", urgency: "low", primaryHub: "Delhi", topCrops: ["Wheat", "Basmati Rice"] },
  "Madhya Pradesh": { demand: "Medium", supply: "Very High", trucks: 130, coldStorage: "Expanding", urgency: "low", primaryHub: "Indore", topCrops: ["Wheat", "Soybean", "Gram"] },
  "Uttar Pradesh": { demand: "High", supply: "High", trucks: 210, coldStorage: "Available", urgency: "medium", primaryHub: "Lucknow", topCrops: ["Wheat", "Potato", "Sugarcane"] },
  "West Bengal": { demand: "High", supply: "High", trucks: 140, coldStorage: "Available", urgency: "medium", primaryHub: "Kolkata", topCrops: ["Rice", "Potato"] },
  Bihar: { demand: "High", supply: "Medium", trucks: 88, coldStorage: "Limited", urgency: "high", primaryHub: "Patna", topCrops: ["Potato", "Rice"] },
  Maharashtra: { demand: "Very High", supply: "High", trucks: 195, coldStorage: "Available", urgency: "medium", primaryHub: "Nagpur", topCrops: ["Onion", "Orange", "Tomato", "Mango"] },
  Gujarat: { demand: "Medium", supply: "High", trucks: 118, coldStorage: "Expanding", urgency: "low", primaryHub: "Ahmedabad", topCrops: ["Cotton", "Groundnut"] },
  Rajasthan: { demand: "Medium", supply: "High", trucks: 105, coldStorage: "Limited", urgency: "low", primaryHub: "Jaipur", topCrops: ["Mustard", "Bajra", "Wheat"] },
  Karnataka: { demand: "High", supply: "High", trucks: 124, coldStorage: "Available", urgency: "medium", primaryHub: "Bengaluru", topCrops: ["Tomato", "Onion", "Banana"] },
  "Andhra Pradesh": { demand: "Medium", supply: "Very High", trucks: 136, coldStorage: "Available", urgency: "low", primaryHub: "Vijayawada", topCrops: ["Tomato", "Rice", "Chilli"] },
  Telangana: { demand: "High", supply: "Medium", trucks: 92, coldStorage: "Expanding", urgency: "medium", primaryHub: "Hyderabad", topCrops: ["Turmeric", "Rice"] },
  "Tamil Nadu": { demand: "High", supply: "Medium", trucks: 115, coldStorage: "Available", urgency: "medium", primaryHub: "Chennai", topCrops: ["Banana", "Rice"] },
  Kerala: { demand: "High", supply: "Low", trucks: 64, coldStorage: "Available", urgency: "high", primaryHub: "Kochi", topCrops: ["Coconut", "Banana"] },
  "Himachal Pradesh": { demand: "Low", supply: "Medium", trucks: 42, coldStorage: "Available", urgency: "low", primaryHub: "Shimla", topCrops: ["Apple", "Tomato"] },
  "Jammu and Kashmir": { demand: "Low", supply: "Medium", trucks: 38, coldStorage: "Limited", urgency: "medium", primaryHub: "Shimla", topCrops: ["Apple"] },
  Chhattisgarh: { demand: "Low", supply: "High", trucks: 74, coldStorage: "Limited", urgency: "low", primaryHub: "Raipur", topCrops: ["Rice"] },
  Odisha: { demand: "Medium", supply: "Medium", trucks: 68, coldStorage: "Limited", urgency: "medium", primaryHub: "Raipur", topCrops: ["Rice"] },
  Assam: { demand: "High", supply: "Low", trucks: 54, coldStorage: "Limited", urgency: "high", primaryHub: "Guwahati", topCrops: ["Rice"] },
};

export default stateData;
