import axios from 'axios'
import { ElMessage } from 'element-plus'
import router from '@/router/index'

// 创建axios实例对象
const request = axios.create({
  baseURL: '/api',
  timeout: 600000
})

// axios请求 request 拦截器
request.interceptors.request.use(
  // 成功回调
  (config) => {
    // 动态添加token请求头
    const data = JSON.parse(localStorage.getItem('loginUser'))
    // 判断data和token是否存在
    if(data && data.token) {
      config.headers.Token = data.token
    }
    return config
  },
  (error) => {
    return Promise.reject(error)
  }
)

// axios的响应 response 拦截器
request.interceptors.response.use(
  (response) => { // 成功回调
    return response.data
  },
  (error) => { // 失败回调
    // 判断后端响应的状态码是否是401
    if(error.response.status === 401) {
      // 提示登录超时
      ElMessage.error('登录超时，请重新登录')
      // 跳转回登录页面
      router.push('/login')
    }
    return Promise.reject(error)
  }
)

export default request