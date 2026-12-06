#pragma once

#include <algorithm>
#include <numeric>
#include <cassert>
#include <vector>
#include <ranges>
#include <random>
#include <cmath>

struct Layer {
    std::vector<float> LastInputs;
    std::vector<float> LastOutputs;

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

struct Network {
    std::vector<Layer> Layers;
    float LearningRate = 0.01; // how much it adjusts weight

    // Forwards and returns the index of the max output
    int Predict(const std::vector<float>& inputs){
        auto results = Forward(inputs);

        auto maxIt = std::max_element(results.begin(), results.end());
        int maxIdx = std::distance(results.begin(), maxIt);

        return maxIdx;
    }

    void TrainModel(const std::vector<float>& inputs, int goalLabel){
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
    Network(const std::vector<int>& layerSizes) {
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
