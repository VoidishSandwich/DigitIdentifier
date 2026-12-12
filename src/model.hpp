#pragma once

#include <filesystem>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <numeric>
#include <cassert>
#include <vector>
#include <ranges>
#include <random>
#include <deque>
#include <cmath>

namespace filesystem = std::filesystem;

template <typename Container>
Container shuffle(Container deck){
    static std::mt19937 rng(std::random_device{}());
    std::ranges::shuffle(deck, rng);
    return deck;
}

struct Layer {
    std::vector<float> LastInputs;
    std::vector<float> LastOutputs;

    // MUST ONLY BE FLOAT, UNLESS Network::ExportState and ::ImportState CHANGED
    std::vector<float> Weights; // 2 dimensional flattened, Neuron x Input
    std::vector<float> Biases;  // 1 dimensional, one Bias per Neuron

    int InputSize;
    int OutputSize;

    // gets Weight from NeuronIdx and InputIdx as Weights are flattened to 1D vector
    float& GetWeight(int neuronIdx, int inputIdx){
        return Weights[(neuronIdx * InputSize) + inputIdx];
    }

    // adjusts Weight at weights[neuron][input] by addition
    void AdjustWeight(int neuronIdx, int inputIdx, float weight){
        Weights[(neuronIdx * InputSize) + inputIdx] += weight;
    }

    // gets Bias from NeuronIdx and InputIdx as Biases are flattened to 1D vector
    float& GetBias(int neuronIdx){
        return Biases[neuronIdx];
    }
    
    // Compute every Neuron in the Layer with Inputs 
    // returns Outputs of layer
    std::vector<float> Forward(const std::vector<float>& inputs, bool doReLU){
        std::vector<float> outputs(OutputSize);
        for (int i = 0; i < OutputSize; ++i){
            outputs[i] = ComputeNeuron(i, inputs, doReLU);
        }

        LastInputs = inputs;
        LastOutputs = outputs;

        return outputs;
    }

    // takes thisOffset which represents this layer's errors respective to each neuron
    // adjusts weight and bias based on the given errors and passes how wrong the last layer's results were
    // returns the previous layer's errors
    std::vector<float> Backward(const std::vector<float>& thisOffsets, float learnRate, bool didReLU){
        std::vector<float> prevErrors(InputSize); // errors of last layer

        for (int neuron = 0; neuron < OutputSize; ++neuron){
            float offset = thisOffsets[neuron];
            if (didReLU && LastOutputs[neuron] <= 0.0f){
                offset = 0.0f; // normalize error if ReLU is done earlier
            }
            Biases[neuron] -= learnRate * offset;
            
            for (int input = 0; input < InputSize; ++input){
                prevErrors[input] += GetWeight(neuron, input) * offset; // this weight * error

                float correction = -offset * LastInputs[input];
                AdjustWeight(neuron, input, learnRate * correction);
            }
        }

        return prevErrors;
    }

    Layer(int inSize, int outSize): InputSize(inSize), OutputSize(outSize){
        Weights.resize(inSize * outSize); // neuron * inputSize
        Biases.resize(outSize, 0.0f);
        LastOutputs.resize(outSize);

        InitWeights();
    }
private:
    void InitWeights(){
        static std::mt19937 gen(std::random_device{}());
        float stdDev = std::sqrt(2.0f / InputSize);
        std::normal_distribution<float> dist(0.0f, stdDev);

        for (float& w : Weights){
            w = dist(gen);
        }
    }

    // Computes a Neuron with given Neuron index and Inputs
    float ComputeNeuron(int neuronIdx, const std::vector<float>& inputs, bool doReLU){
        float biasSum = Biases[neuronIdx];

        for (int i = 0; i < InputSize; ++i){
            biasSum += GetWeight(neuronIdx, i) * inputs[i];
        }

        return doReLU ? std::max(0.0f, biasSum) : biasSum;
    }
};

////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////

using Experience = std::pair<std::vector<float>, int>; // inputs, goalLabel
using ExperienceBuffer = std::vector<std::deque<Experience>>;

inline constexpr char nosave[] = "\nNothing is imported. Do NOT save network unless intended.";

struct Network {
    std::vector<Layer> Layers;
    std::string FileName;

    ExperienceBuffer TrainingBuffer = ExperienceBuffer(10);

    float LearningRate = 0.005; 
    int BufferSize = 16; // THIS SHALL NEVER EXCEED 128
    int TrainEpoch = 5;

    uint32_t EpochesTrained = 0;
    uint32_t ImagesTrained = 0;

    bool ExportState(std::string& errorMsg) const {
        std::string tempFile = FileName + ".tmp";
        std::ofstream outStream(tempFile, std::ios::binary);
        if (!outStream){
            errorMsg = "Failed to open ofstream when exporting.";
            return false;
        };

        for (std::deque<Experience> digitExp: TrainingBuffer){
            uint8_t size = static_cast<uint8_t>(digitExp.size());
            outStream.write(reinterpret_cast<const char*>(&size), sizeof(uint8_t));

            for (Experience exp: digitExp){
                std::vector<float> inputs = exp.first;
                size_t inputSize = inputs.size(); 
                outStream.write(reinterpret_cast<const char*>(&inputSize), sizeof(size_t));
                outStream.write(reinterpret_cast<const char*>(inputs.data()), inputs.size() * sizeof(float));
                outStream.write(reinterpret_cast<const char*>(&exp.second), sizeof(int));
            }
        }

        size_t layersNum = Layers.size();
        outStream.write(reinterpret_cast<const char*>(&layersNum), sizeof(layersNum));

        for (const auto& layer: Layers){
            int inSize = layer.InputSize;
            int outSize = layer.OutputSize;
            outStream.write(reinterpret_cast<const char*>(&inSize), sizeof(inSize));
            outStream.write(reinterpret_cast<const char*>(&outSize), sizeof(outSize));

            outStream.write(reinterpret_cast<const char*>(layer.Weights.data()), layer.Weights.size() * sizeof(float));
            outStream.write(reinterpret_cast<const char*>(layer.Biases.data()), layer.Biases.size() * sizeof(float));
        }

        outStream.close();
        if (!outStream.good()){
            errorMsg = "Failed while writing network state to " + tempFile + ".";
            std::error_code removeError;
            filesystem::remove(tempFile, removeError);
            return false;
        }

        std::error_code err;
        filesystem::rename(tempFile, FileName, err);
        if (err){
            errorMsg = "Could not move saved state to " + FileName + ": " + err.message();
            return false;
        }

        errorMsg.clear();
        return true;
    }

    bool ImportState(std::string& errorMsg){
        std::ifstream inStream(FileName, std::ios::binary);
        if (!inStream) {
            errorMsg = std::string("Failed to open import stream.") + nosave;
            return false;
        };
        
        if (inStream.peek() == std::ifstream::traits_type::eof()){
            errorMsg = ""; // maybe no data at all for first time
            return false;
        }

        ExperienceBuffer expBuffer(10);
        for (int i = 0; i < 10; ++i){
            uint8_t expBufferSize = 0;
            inStream.read(reinterpret_cast<char*>(&expBufferSize), sizeof(uint8_t));

            std::deque<Experience> digitBuffer(expBufferSize);
            for (auto& experience: digitBuffer){
                Experience newExp;
                size_t inputSize = 0;

                inStream.read(reinterpret_cast<char*>(&inputSize), sizeof(size_t));
                if (inputSize > 48 * 48){
                    errorMsg = std::string("Training Buffer (experience i-size) appears corrupted") + nosave;
                    return false;
                }
                newExp.first.resize(inputSize);

                inStream.read(reinterpret_cast<char*>(newExp.first.data()), inputSize * sizeof(float));
                inStream.read(reinterpret_cast<char*>(&newExp.second), sizeof(int));
                
                experience = newExp;
            }
            expBuffer[i] = digitBuffer;
        }
        
        ///////////////////////// NETWORK /////////////////////////////
        size_t layersNum = 0;
        inStream.read(reinterpret_cast<char*>(&layersNum), sizeof(size_t));

        if (layersNum > 4096){
            errorMsg = std::string("Network data (layersNum) appears corrupted.") + nosave;
            return false;
        }
        std::vector<std::vector<float>> weights(layersNum);
        std::vector<std::vector<float>> biases(layersNum);

        for (size_t i = 0; i < layersNum; ++i){
            int inSize = 0, outSize = 0;
            inStream.read(reinterpret_cast<char*>(&inSize), sizeof(int));
            inStream.read(reinterpret_cast<char*>(&outSize), sizeof(int));

            if (inSize > 3000 || outSize > 1000){
                errorMsg = std::string("Network data (iosize) appears corrupted.") + nosave;
                return false;
            }
            std::vector<float> thisWeights(inSize * outSize);
            std::vector<float> thisBiases(outSize);

            inStream.read(reinterpret_cast<char*>(thisWeights.data()), inSize * outSize * sizeof(float));
            inStream.read(reinterpret_cast<char*>(thisBiases.data()), outSize * sizeof(float));

            weights[i] = thisWeights;
            biases[i] = thisBiases;
        }

        inStream.close();
        if (!inStream.good()){
            errorMsg = std::string("Failed while importing network.") + nosave;
            return false;
        }
        
        TrainingBuffer = expBuffer;

        for (size_t i = 0; i < layersNum; ++i){
            auto& layer = Layers[i];
            layer.Weights = std::move(weights[i]);
            layer.Biases = std::move(biases[i]);
        }

        return true;
    }

    bool ResetState(){
        std::ofstream outStream(FileName, std::ios::binary);
        if (!outStream){
            return false;
        };
        outStream.close();

        // reset in session
        for (auto& currentLayer: Layers){
            currentLayer = Layer(currentLayer.InputSize, currentLayer.OutputSize);
        }

        TrainingBuffer = std::vector<std::deque<Experience>>(10);

        return true;
    }

    // Forwards and returns the index of the max output
    std::vector<float> Predict(const std::vector<float>& inputs){
        auto results = Forward(inputs);
        return SoftMax(results);
    }
    
    // Trains the model on the given digit AS WELL AS previous experiences
    // shuffles the experience every epoch
    void TrainDigit(int digit, const std::vector<float>& inputs){
        auto& buffer = TrainingBuffer[digit];
        if (buffer.size() >= BufferSize) {
            buffer.pop_front();
        }
        buffer.emplace_back(inputs, digit);

        for (int i = 0; i < TrainEpoch; ++i){
            std::vector<Experience> newBuffer;
            newBuffer.reserve(BufferSize * 10);

            for (std::deque<Experience> digitExp: TrainingBuffer){
                for (Experience exp: digitExp){
                    newBuffer.push_back(exp);
                }
            }
            newBuffer = shuffle(newBuffer);

            for (auto& [expInputs, goal]: newBuffer){
                Backward(expInputs, goal);
            }
        }
    }

    void Backward(const std::vector<float>& inputs, int goalLabel){
        auto results = SoftMax(Forward(inputs));
        auto offsets = results; // confidence = offset for incorrect answers anyway

        offsets[goalLabel] -= 1.0f; // punish uncertainty for correct answer (eg 70% => -30% offset)

        bool didReLU = false;
        for (auto& layer: std::views::reverse(Layers)){
            offsets = layer.Backward(offsets, LearningRate, didReLU);
            didReLU = true;
        }
    }

    // n-1 Layers will be created for a LayerSize n
    Network(std::vector<int> layerSizes, const std::string& dataFn): FileName(dataFn) {
        assert(layerSizes.size() >= 2);

        for (size_t i = 0; i < layerSizes.size() - 1; ++i){
            Layers.emplace_back(layerSizes[i], layerSizes[i + 1]);
        }
    }
private:
    // continuously loop through layers and forwarding outputs to next layer
    // for first layer, Inputs might be raw data to be analyzed
    std::vector<float> Forward(const std::vector<float>& inputs){
        std::vector<float> latestInputs = inputs;
        for (size_t i = 0; i < Layers.size(); ++i){
            latestInputs = Layers[i].Forward(latestInputs, i < Layers.size() - 1); 
        }
        return latestInputs;
    }

    // takes Inputs and e^ all of them, then divide each by sum
    // basically, converts the scores such that they add up to 1.0
    // though, slightly higher scores can be exponentially as higher after being e^'ed
    std::vector<float> SoftMax(const std::vector<float>& inputs){
        std::vector<float> probabilities(inputs.size()); // resize first
        float maxInput = *std::max_element(inputs.begin(), inputs.end());

        for (size_t i = 0; i < inputs.size(); ++i){
            probabilities[i] = std::exp(inputs[i] - maxInput);
        }

        float sum = std::accumulate(probabilities.begin(), probabilities.end(), 0.0f);
        for (float& score: probabilities){
            score /= sum;
        }
        return probabilities;
    }
};
